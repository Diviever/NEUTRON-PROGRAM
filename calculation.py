"""
calculation.py — physics of the multilayer mirror (no GUI code)

    Material                 one material of the repeating unit: name, potential, ε, thickness law,
                             roughness σ and profile (erf / lin / exp mix) of its upper boundary
    step_fraction(), reach() the shape of one rough boundary: weighted mix of erf, linear and exponential steps
    interlayer_factor(), roughness_factors()   the same shape in q space: Fourier transform of the step's
                             derivative, and the factors it gives a boundary's reflection and transmission
    Interface                the non-ideal parts of the stack: how roughness is calculated ("factor" or
                             "slices"), slicing, chaos of σ, random thickness errors of the layers
    build_stack(...)         METHOD 1:   materials + N + ambient + substrate + interface
                                         -> values[], thicknesses[], roughness
                                         (values = neutron potentials V or X-ray permittivities ε of the same structure)
    neutron_reflectivity()   METHOD 2.1: potentials[], thicknesses[], q[], roughness          ->  R(q) for neutrons
                             (gradient=True: also dR/d(thickness) of every layer, for the optimizer)
    xray_reflectivity()      METHOD 2.2: permittivities[], thicknesses[], q[], λ, roughness   ->  R(q) for X-rays

Two ways to include the roughness (Interface.method):
    "factor"  sharp layers; the reflection and transmission of every boundary are multiplied by factors made
              from the Fourier transform of its roughness profile (convolution in z = multiplication in q).
              Fast: one step per layer. The idea of Multifitting (Svechnikov 2020, Eq. 2), here with the
              Névot–Croce / Vidal–Vincent form. Good while σ is well below the layer thicknesses.
    "slices"  the rough profile itself (convolution of the sharp profile with the roughness), cut into thin
              slices. Exact also when neighbouring transitions overlap or the layers intermix, but slow:
              thousands of slices instead of one step per layer.
    energy_from_k(), k_from_energy(), glancing_angle(), q_from_angle()   neutron beam conversions
    xray_wavelength(), xray_energy()                                    X-ray beam conversions

Both the plots and the optimizer call only these methods.
Units: potential in µeV, thickness in Å, q and k in Å⁻¹, neutron energy in meV, X-ray energy in keV,
angle in degrees. ε is the complex dielectric permittivity (dimensionless, ε = n² ≈ 1 − 2δ + 2iβ).

Note: with real potentials (no absorption) the neutron R depends only on q = 2·k·sin θ, not on the
beam energy itself. The energy decides at which glancing angle θ a given q is reached.
"""
import math

import numpy as np

erf = np.vectorize(math.erf, otypes=[float])              # error function for numpy arrays (no scipy needed)

# Physical constants (not parameters)
HBAR2_2M = 81.8042 / (4.0 * np.pi**2)      # ħ²/2mₙ = 2.0721 meV·Å²:   E = HBAR2_2M · k²
H_OVER_M = 3956.03                          # h/mₙ in m/s·Å:              v = H_OVER_M / λ
KZ2_PER_UEV = 1e-3 / HBAR2_2M               # kz² [Å⁻²] produced by 1 µeV:  kz² = (q/2)² − KZ2_PER_UEV · V
HC_KEV_A = 12.398419843                     # h·c in keV·Å:                λ = HC_KEV_A / E   (X-rays)


# ==============================================================================
# Material
# ==============================================================================
class Material:
    """
    One material of the repeating unit (e.g. Ni or Ti). Every structure is N periods of the materials
    in table order; each material has its own thickness in every period (its thickness array).

    name       str
    potential  float, µeV — neutron effective potential
    epsilon    complex   — X-ray dielectric permittivity ε = ε' + iε'' at the X-ray energy in use
    sigma      float, Å  — default rms roughness of the UPPER boundary of every layer of this material
    layer_sigmas   individual upper-boundary roughnesses (Å), indexed by period, top first
    individual_sigma   use layer_sigmas for the periods that have individual values
    profile    [w_erf, w_lin, w_exp], each 0 … 1 — shape of that boundary: mix of the three steps
               (see step_fraction; [1, 0, 0] = pure erf, Gaussian roughness)
    mode       "linear", "poly", "user", "stack" or "hybrid" — how the thicknesses are specified:
    linear     [d_start, d_end]   thickness (Å) at t = 0 (substrate side) and t = 1 (top side)
    poly       [c0, c1, c2, ...]  d(t) = c0 + c1·t + c2·t² + ...   (Å)
    user       [d_1, d_2, ...]    thickness (Å) in every period, TOP period first (e.g. from a structure file)
    stack      [(count, d), ...]   runs of equal per-layer thickness d (Å), TOP group first
    hybrid     one contiguous stack section plus a linear or polynomial law on the full-depth coordinate
    thickness_drift  signed linear drift (% of nominal thickness per period, positive towards the substrate)

    thicknesses(N) gives the nominal thickness in each of the N periods, top period first.
    t is the relative position of a period: t = 1 for the top period, t = 0 for the one on the substrate.
    """

    def __init__(self, name, potential, linear=(50.0, 50.0), degree=4, epsilon=1.0 + 0.0j, sigma=0.0,
                 profile=(1.0, 0.0, 0.0), thickness_drift=0.0):
        self.name = name
        self.potential = float(potential)
        self.epsilon = complex(epsilon)
        self.sigma = float(sigma)
        self.layer_sigmas = np.zeros(0)
        self.individual_sigma = False
        self.profile = np.array(profile, dtype=float)       # weights of erf, lin, exp
        self.thickness_drift = float(thickness_drift)
        self.linear = np.array(linear, dtype=float)
        self.poly = np.zeros(degree + 1)
        self.user = np.zeros(0)
        self.stack = ()
        self.hybrid_stack = ()
        self.hybrid_law = "linear"
        self.hybrid_repeats = 1
        self.hybrid_periods = 0
        self.hybrid_substrate = True
        self.mode = "linear"

    def continuous_thickness(self, t, law):
        if law == "linear":
            return self.linear[0] + (self.linear[1] - self.linear[0]) * t
        return np.polynomial.polynomial.polyval(t, self.poly)

    def thickness(self, t):
        """Thickness at relative position t (a number or an array of numbers)."""

        if self.mode in ("linear", "poly"):
            return self.continuous_thickness(t, self.mode)
        if self.mode == "hybrid":
            N = self.hybrid_repeats
            count = self.stack_period_count(N)
            values = self.continuous_thickness(np.asarray(t), self.hybrid_law)
            if not count:
                return values
            index = np.clip(np.rint((1.0 - np.asarray(t)) * (N - 1)), 0, N - 1).astype(int)
            in_stack = index >= N - count if self.hybrid_substrate else index < count
            return np.where(in_stack, self.thicknesses(N)[index], values)
        if self.mode == "stack":
            ends = np.cumsum([count for count, _ in self.stack])
            widths = np.array([width for _, width in self.stack], dtype=float)
            periods = np.clip(np.rint((1.0 - np.asarray(t)) * (ends[-1] - 1)), 0, ends[-1] - 1)
            return widths[np.searchsorted(ends, periods, side="right")]
        
        values = self.user[::-1]                            # user values from the substrate (t = 0) up

        if values.size < 2:
            return (values[0] if values.size else 0.0) + 0.0 * np.asarray(t)
        
        return np.interp(t, np.linspace(0.0, 1.0, values.size), values)

    def thicknesses(self, N):
        """Thickness array: one value per period, top period first. A user array of length N is used as it is;
        for any other N (and for the linear / polynomial laws) d(t) is sampled at t = 1 … 0.
        Stack and hybrid modes expand their groups directly without interpolation."""

        if self.mode in ("stack", "hybrid"):
            groups = self.stack_groups(N)
            stack = np.repeat([width for _, width in groups], [count for count, _ in groups])
            if self.mode == "stack":
                return stack
            profile = self.reference_thicknesses(N)
            if stack.size:
                section = slice(-stack.size, None) if self.hybrid_substrate else slice(0, stack.size)
                profile[section] = stack
            return profile
        if self.mode == "user" and self.user.size == N:
            return self.user.copy()
        
        t = np.linspace(1.0, 0.0, N) if N > 1 else np.zeros(1)

        return np.asarray(self.thickness(t), dtype=float) * np.ones(N)

    def reference_thicknesses(self, N):
        """Nominal profile used to locate the hybrid boundary before replacing its stack section."""
        if self.mode != "hybrid":
            return self.thicknesses(N)
        t = np.linspace(1.0, 0.0, N) if N > 1 else np.zeros(N)
        return self.continuous_thickness(t, self.hybrid_law)

    def stack_period_count(self, N):
        return min(N, self.hybrid_periods) if self.mode == "hybrid" else N

    def stack_groups(self, N):
        """Effective groups at N periods. Shorter structures end earlier, and the final group fills any remainder."""
        stored = self.hybrid_stack if self.mode == "hybrid" else self.stack
        groups = []
        remaining = self.stack_period_count(N)
        for index, (count, width) in enumerate(stored):
            if remaining <= 0:
                break
            count = remaining if index == len(stored) - 1 else min(count, remaining)
            groups.append((count, width))
            remaining -= count
        return groups

    def set_stack_groups(self, groups):
        if self.mode == "hybrid":
            self.hybrid_stack = tuple(groups)
        else:
            self.stack = tuple(groups)

    def switch_to_stack(self, N):
        """Use the saved groups, or start with one group of the current mean layer thickness."""
        if not self.stack:
            width = float(np.maximum(self.thicknesses(N), 0.0).mean())
            self.stack = ((N, width),)
        self.mode = "stack"

    def switch_to_hybrid(self):
        if not self.hybrid_stack and self.mode in ("linear", "poly"):
            self.hybrid_law = self.mode
        self.mode = "hybrid"

    def set_hybrid_boundary(self, N, count, substrate_side):
        """Move the shared boundary; initialise a new stack from the reference section's mean."""
        self.hybrid_repeats = N
        self.hybrid_periods = min(max(0, count), N)
        self.hybrid_substrate = substrate_side
        if self.hybrid_periods and not self.hybrid_stack:
            reference = self.reference_thicknesses(N)
            size = self.hybrid_periods
            section = reference[-size:] if substrate_side else reference[:size]
            self.hybrid_stack = ((size, float(np.maximum(section, 0.0).mean())),)

    def roughnesses(self, N):
        """Upper-boundary roughness by period. New periods use the material's default σ."""
        values = np.full(N, self.sigma, dtype=float)
        if self.individual_sigma:
            count = min(N, self.layer_sigmas.size)
            values[:count] = self.layer_sigmas[:count]
        return values

    def set_layer_sigmas(self, values):
        """Update the available periods, keeping values beyond the current period count."""
        self.layer_sigmas = np.concatenate((values, self.layer_sigmas[len(values):]))

    def switch_to_poly(self, N=None):
        """Poly mode that starts from the current thicknesses: the straight line (c0 = d_start,
        c1 = d_end − d_start), or a least-squares fit of the user or stack array."""

        degree = len(self.poly) - 1
        if self.mode in ("user", "stack", "hybrid"):
            values = self.user
            if self.mode == "stack":
                values = self.thicknesses(N if N is not None else sum(count for count, _ in self.stack))
            elif self.mode == "hybrid":
                values = self.thicknesses(N if N is not None else self.hybrid_repeats)
            self.poly.fill(0.0)
            if values.size > 1:
                t = np.linspace(1.0, 0.0, values.size)
                fit = np.polynomial.polynomial.polyfit(t, values, min(degree, values.size - 1))
                self.poly[:fit.size] = fit
            elif values.size:
                self.poly[0] = values[0]

        else:
            self.poly.fill(0.0)
            self.poly[0] = self.linear[0]
            self.poly[1] = self.linear[1] - self.linear[0]
        self.mode = "poly"

    def switch_to_user(self, N):
        """Use the saved user array, or expand the current stack, hybrid or new profile."""

        if self.mode in ("stack", "hybrid") or self.user.size == 0:
            self.user = np.maximum(self.thicknesses(N), 0.0)
        self.mode = "user"

    def set_degree(self, degree):
        """Change the polynomial degree, keeping the existing coefficients."""

        new_poly = np.zeros(degree + 1)
        n = min(len(self.poly), len(new_poly))
        new_poly[:n] = self.poly[:n]
        self.poly = new_poly


def hybrid_period_limit(materials, N, threshold, substrate_side):
    """Length of the contiguous end section with reference period thickness D ≤ threshold."""
    periods = sum((np.maximum(material.reference_thicknesses(N), 0.0) for material in materials), np.zeros(N))
    limit = threshold + 8 * np.spacing(float(threshold))
    thin = (periods[::-1] if substrate_side else periods) <= limit
    outside = np.flatnonzero(~thin)
    count = int(outside[0]) if outside.size else N
    return count, bool(np.any(thin[count:]))


# ==============================================================================
# Shape of one rough boundary (as in Multifitting, Svechnikov 2020, Eq. 3 and Table 2)
# ==============================================================================
PROFILE_NAMES = ("erf", "lin", "exp")
REACH = (4.0, math.sqrt(3.0), 7.0)          # each step is complete (to ~3·10⁻⁵) at ±REACH·σ


def profile_weights(weights):
    """The weights [erf, lin, exp] made ≥ 0 and normalized to a sum of 1 (all zero -> pure erf)."""

    clipped_weights = np.clip(np.asarray(weights, dtype=float), 0.0, None)

    return clipped_weights / clipped_weights.sum() if clipped_weights.sum() > 0 else np.array([1.0, 0.0, 0.0])


def step_fraction(x, sigma, weights):
    """
    How far (0 … 1) a boundary of rms width σ has gone at distance x (array, Å) from its centre.
    All three steps have the same rms width σ; the boundary is their weighted mix:

        erf   ½·(1 + erf(x / √2σ))                       Gaussian roughness, smooth
        lin   straight ramp from −√3σ to +√3σ            uniform mixing zone
        exp   ½·exp(√2·x/σ) for x ≤ 0,                   steep in the middle with long tails
              1 − ½·exp(−√2·x/σ) for x > 0

        F(x) = (w_erf·erf + w_lin·lin + w_exp·exp) / (w_erf + w_lin + w_exp)
    """
    weights_normalize = profile_weights(weights)

    x = np.asarray(x, dtype=float)
    F = np.zeros(x.shape)

    if weights_normalize[0] > 0:
        F += weights_normalize[0] * 0.5 * (1.0 + erf(x / (math.sqrt(2.0) * sigma)))

    if weights_normalize[1] > 0:
        F += weights_normalize[1] * np.clip(0.5 + x / (math.sqrt(12.0) * sigma), 0.0, 1.0)

    if weights_normalize[2] > 0:
        tail = 0.5 * np.exp(-math.sqrt(2.0) * np.abs(x) / sigma)
        F += weights_normalize[2] * np.where(x <= 0, tail, 1.0 - tail)

    return F


def interlayer_factor(Q_pow2, sigma, weights):
    """
    Fourier transform of the derivative of the mixed step (step_fraction) at wave vector Q, given Q² (may be
    complex): 
    - how much of a boundary's sharp reflection survives the roughness.

        erf   exp(−Q²σ²/2)
        lin   sin(√3·σ·Q) / (√3·σ·Q)
        exp   1 / (1 + Q²σ²/2)

    """
    weights_normalize = profile_weights(weights)
    Q_pow2 = np.asarray(Q_pow2, dtype=complex)
    interlayer_factor = np.zeros(Q_pow2.shape, dtype=complex)

    if weights_normalize[0] > 0:
        interlayer_factor += weights_normalize[0] * np.exp(-Q_pow2 * sigma**2 / 2.0)

    if weights_normalize[1] > 0:
        u = math.sqrt(3.0) * sigma * np.sqrt(Q_pow2)
        small = np.abs(u) < 1e-9
        interlayer_factor += weights_normalize[1] * np.where(small, 1.0, np.sin(u) / np.where(small, 1.0, u))

    if weights_normalize[2] > 0:
        interlayer_factor += weights_normalize[2] / (1.0 + Q_pow2 * sigma**2 / 2.0)

    return interlayer_factor


def roughness_factors(kz_upper, kz_lower, sigma, weights):
    """
    Factors of a rough boundary for the Parratt recursion (Névot–Croce for r, Vidal–Vincent for t,
    written with the transform of the chosen profile, so erf / lin / exp mixes work the same way):
        r  -> r⁰ · W,          W = transform(Q² = 4·kz_upper·kz_lower)
        t·t' -> (1 − r⁰²) · T,   T = 1 / transform(Q² = (kz_upper − kz_lower)²)²
    For erf: W = exp(−2·kz_u·kz_l·σ²), T = exp((kz_u − kz_l)²·σ²).
    The transmission part matters below the critical edges (evanescent layers); without it (r only) R can
    even exceed 1 there.
    """
    W = interlayer_factor(4.0 * kz_upper * kz_lower, sigma, weights)

    T = 1.0 / interlayer_factor((kz_upper - kz_lower) ** 2, sigma, weights) ** 2
    
    return W, T


def reach(sigma, weights):
    """Distance from the boundary centre beyond which the mixed step is complete: the widest step used."""
    weights_normalize = profile_weights(weights)

    return sigma * max(reach for reach, wk in zip(REACH, weights_normalize) if wk > 0)


# ==============================================================================
# Slicing of the rough boundaries
# ==============================================================================
class Interface:
    """
    The non-ideal parts of the stack: random thickness errors of the layers and how the roughness of the
    boundaries is calculated. The roughness itself belongs to the media
    (as in Multifitting): material.roughnesses(N) and material.profile describe the UPPER boundary of each
    layer, substrate.sigma / substrate.profile the boundary between the last layer and the substrate.

    The nominal layers keep their thicknesses. Only the profile (V or ε) is blurred:
    the sharp jump at boundary z_b becomes the smooth step  jump · F((z − z_b) / σ_b)  (F = step_fraction).
    Steps of neighbouring boundaries simply add up, i.e. the sharp profile is convolved with
    the roughness distribution. So when σ reaches the layer thickness the contrast between the
    materials fades, and for σ ≫ period the stack becomes the average (fully intermixed) medium.

    method    "factor": sharp layers, reflection and transmission × roughness_factors (fast, like Multifitting)
              "slices": the blurred profile below, cut into slices (exact for overlapping transitions, slow)
    slice_thickness   ("slices" only) each transition (z_b − reach … z_b + reach) is cut into n = ⌈2·reach / d⌉ equal
              slices of thickness ≤ d (Å). Equal slices act as a grating with a false Bragg peak at
              q = 2π/d, so keep d ≤ π/(4·q_max). A boundary with σ = 0 stays a sharp step (no slices).
    chaos     0 … 1: every boundary gets its own width σ_b · (1 + chaos·u), u random in [−1, 1]
    thickness_error   relative random error of every layer thickness (0.02 = 2 %): d → d·(1 + e), with e
              "gauss":   normal distribution, standard deviation = thickness_error
              "uniform": evenly between −thickness_error and +thickness_error (standard deviation = error/√3)
              The errors are applied to the ideal thicknesses first; the roughness then sits on the boundaries
              of this real stack.
    seed      start of the random numbers — same seed, same structure (reproducible curves and gradients).
              Another seed gives another realization of the errors (thickness and chaos).
    """

    def __init__(self, method="factor", slice_thickness=2.0, chaos=0.0, seed=1,
                 thickness_error=0.0, error_shape="gauss"):
        self.method = method
        self.slice_thickness = float(slice_thickness)
        self.chaos = float(chaos)
        self.seed = int(seed)
        self.thickness_error = float(thickness_error)
        self.error_shape = error_shape

    def thickness_factors(self, n_layers, drift=0.0):
        """Multipliers 1 + drift + noise. The thickness noise uses a separate random stream from chaos."""

        factors = np.ones(n_layers) + drift
        if self.thickness_error <= 0:
            return factors

        random = np.random.default_rng([self.seed, 1])

        if self.error_shape == "uniform":
            error = random.uniform(-1.0, 1.0, n_layers)
        else:
            error = random.standard_normal(n_layers)

        return factors + self.thickness_error * error

    def n_slices(self, sigma_b, weights):
        """Number of slices across one transition of width σ_b and this profile (0 for a sharp boundary)."""
        return math.ceil(2.0 * reach(sigma_b, weights) / self.slice_thickness) if sigma_b > 0 else 0


# ==============================================================================
# METHOD 1: the layer stack
# ==============================================================================
def thickness_drift_offsets(materials, N):
    """Fractional thickness changes by period (top first) and by material."""
    centered_period = np.arange(N) - (N - 1) / 2
    slopes = np.array([material.thickness_drift for material in materials]) / 100.0
    return centered_period[:, None] * slopes


def build_stack(materials, N, ambient, substrate, interface, quantity="potential", graded=None):
    """
    Returns three things, ordered from the ambient medium (first element) to the substrate (last element):

        values       quantity = "potential": neutron potentials V (µeV)
                     quantity = "epsilon":   X-ray permittivities ε (complex)
        thicknesses  (Å)    — ambient and substrate are semi-infinite and get 0
        roughness    (widths σ_b, profiles w_b) of every boundary b, for the reflectivity methods;
                     None when the roughness is already in the values (graded stack)

    ambient, substrate: Material objects for the media above and below the stack
    (only their potential / epsilon and, for the substrate, sigma and profile are used).
    Both quantities go through the same steps, so neutrons and X-rays see the same structure.

    1. Sharp stack: N periods of all materials in list order; period k uses material.thicknesses(N)[k].
       Every boundary gets the σ and profile of the medium below it. Layers with thickness ≤ 0 (a negative
       polynomial, or a material missing from a period of a file structure) are left out.
       Real thickness = nominal thickness × (1 + centered linear drift + random error).
       Chaos: every σ_b is changed by its own random factor (1 + chaos·u).
       interface.method == "factor" (and graded not True): this sharp stack is returned with its roughness.
    2. Graded stack (method "slices", or graded=True e.g. for the depth plots): every boundary with σ > 0 is
       blurred (step_fraction) and cut into Interface.n_slices(σ, profile) slices; the flat middle of a layer
       stays one slice. Total slices ≈ Σ over boundaries of n_slices + one per layer middle.
    """
    # ---- 1. sharp stack: value of every medium, depth, roughness and profile of every boundary ----

    values = [getattr(ambient, quantity)]

    sigmas, shapes = [], []
                                     # σ and profile of the upper boundary of each layer
    layer_thickness = []
    layer_drift = []

    thickness_arrays = [material.thicknesses(N) for material in materials]   # each: N values, top period first
    sigma_arrays = [material.roughnesses(N) for material in materials]

    for period, offsets in enumerate(thickness_drift_offsets(materials, N)):
        for material, d, sigma, drift in zip(materials, thickness_arrays, sigma_arrays, offsets):
            if d[period] <= 0:
                continue
            sigmas.append(sigma[period])                    # upper boundary of this layer
            shapes.append(material.profile)
            values.append(getattr(material, quantity))      # material.potential or material.epsilon
            layer_thickness.append(d[period])
            layer_drift.append(drift)

    factors = interface.thickness_factors(len(layer_thickness), layer_drift)
    layer_thickness = list(np.maximum(np.array(layer_thickness) * factors, 0.0))
    boundaries = list(np.concatenate(([0.0], np.cumsum(layer_thickness))))   # top of each layer, then the substrate
    sigmas.append(substrate.sigma)
    shapes.append(substrate.profile)
    values.append(getattr(substrate, quantity))

    random = np.random.default_rng(interface.seed)
    widths = np.array(sigmas) * (1.0 + interface.chaos * random.uniform(-1.0, 1.0, len(boundaries)))
    widths = np.maximum(widths, 0.0)

    if not (graded or (graded is None and interface.method == "slices")):
        thicknesses = np.array([0.0] + layer_thickness + [0.0])
        return np.array(values), thicknesses, (widths, shapes)

    # ---- 2. graded stack ----
    jumps = np.diff(values)                                 # jump of V (or ε) at every boundary

    # slice edges: all boundaries + n_slices(σ_b) equal slices across every rough transition

    edges = list(boundaries)

    for z_b, w, shape in zip(boundaries, widths, shapes):
        if w > 0:
            r = reach(w, shape)
            edges.extend(np.linspace(z_b - r, z_b + r, interface.n_slices(w, shape) + 1))

    edges = np.unique(np.round(edges, 6))
    centres = 0.5 * (edges[:-1] + edges[1:])

    # value at every slice centre: value_top + Σ jump_b · F((z − z_b)/σ_b)   (sharp boundary: plain step)

    smooth = np.full(centres.size, values[0], dtype=np.result_type(jumps, float))   # float for V, complex for ε
    passed = np.zeros(centres.size + 1, dtype=smooth.dtype) # steps that are complete from slice i on

    for z_b, w, shape, jump in zip(boundaries, widths, shapes, jumps):
        r = reach(w, shape)
        lo, hi = np.searchsorted(centres, [z_b - r, z_b + r])
        if hi > lo:
            smooth[lo:hi] += jump * step_fraction(centres[lo:hi] - z_b, w, shape)
        passed[hi] += jump
    smooth += np.cumsum(passed)[:-1]

    values = np.concatenate(([values[0]], smooth, [values[-1]]))
    thicknesses = np.concatenate(([0.0], np.diff(edges), [0.0]))
    
    return values, thicknesses, None


# ==============================================================================
# The Parratt recursion (used by METHOD 2.1 and 2.2)
# ==============================================================================
def parratt(values, thicknesses, kz_of, fresnel, roughness=None, gradient=False):
    """
    Specular reflectivity |r|² of the stack, starting inside the substrate (no reflected wave there) and
    working up to the ambient medium. At boundary j (medium j above, j+1 below):

        X_j = [r_j + (t_j·t'_j + r_j²)·X_j+1·p] / [1 + r_j·X_j+1·p],   p = exp(2i·kz_j+1·d_j+1)

    p is the round trip through layer j+1. For a sharp boundary t·t' = 1 − r², which gives the usual
    X_j = (r_j + X_j+1·p) / (1 + r_j·X_j+1·p).

    kz_of(value)                   z component of the wave number in a medium with this V or ε (array over q)
    fresnel(kz_u, kz_l, v_u, v_l)  Fresnel reflection coefficient of the boundary upper / lower
    roughness = (σ_b, profile_b) of every boundary (sharp stack): r and t·t' get the roughness_factors.

    For a sharp stack kz is computed once per distinct medium (there are only a few) and the roughness
    factors once per distinct (medium above, medium below, σ, profile).

    gradient=True also returns dR/dd for the thickness d of every layer (rows: layers top first, i.e.
    thicknesses[1:-1]; columns: q), in one extra pass from the top down (chain rule through the recursion):
        X_j = f_j(Y_j),  Y_j = X_j+1·p_j,  f_j'(Y) = t·t' / (1 + r·Y)²,  ∂Y_j/∂d_j+1 = 2i·kz_j+1·Y_j
        ∂X_0/∂d_j+1 = G_j · f_j'(Y_j) · 2i·kz_j+1·Y_j,   G_0 = 1,  G_j+1 = G_j · f_j'(Y_j) · p_j
        dR/dd = 2·Re(conj(X_0) · ∂X_0/∂d)
    The cost is about that of a second reflectivity calculation, whatever the number of layers.
    """
    kz_cache, factor_cache = {}, {}

    def kz(value):
        if roughness is None:                               # graded stack: (almost) every slice is different
            return kz_of(value)
        if value not in kz_cache:
            kz_cache[value] = kz_of(value)
        return kz_cache[value]

    X = 0.0                                                 # reflection amplitude below the current boundary
    kz_lower, v_lower = kz(values[-1]), values[-1]
    saved = {}                                              # gradient: per boundary j (Y, f', p, kz below)
    for j in range(len(values) - 2, -1, -1):
        v_upper = values[j]
        kz_upper = kz(v_upper)
        r0 = fresnel(kz_upper, kz_lower, v_upper, v_lower)  # sharp boundary j / j+1
        r, tt = r0, 1.0 - r0 * r0
        if roughness is not None and roughness[0][j] > 0:
            key = (v_upper, v_lower, float(roughness[0][j]), tuple(roughness[1][j]))
            if key not in factor_cache:
                factor_cache[key] = roughness_factors(kz_upper, kz_lower, roughness[0][j], roughness[1][j])
            W, T = factor_cache[key]
            r, tt = r0 * W, (1.0 - r0 * r0) * T
        if j + 1 < len(values) - 1:                         # a layer below this boundary (not the substrate)
            p = np.exp(2j * kz_lower * thicknesses[j + 1])
            Xp = X * p
            if gradient:
                saved[j] = (Xp, tt / (1.0 + r * Xp) ** 2, p, kz_lower)
            X = (r + (tt + r * r) * Xp) / (1.0 + r * Xp)
        else:
            X = r
        kz_lower, v_lower = kz_upper, v_upper
    R = np.abs(X) ** 2
    if gradient:
        dR = np.zeros((len(values) - 2, np.size(X)))
        G = np.ones_like(X)                                 # ∂X_0/∂X_j, from the top down
        for j in range(len(values) - 2):
            Y, f_prime, p, kz_layer = saved[j]
            dX0 = G * f_prime * 2j * kz_layer * Y           # ∂X_0/∂d of layer j+1
            dR[j] = 2.0 * np.real(np.conj(X) * dX0)
            G = G * f_prime * p
    if roughness is not None:
        # the factors are an approximation: at narrow resonances below a critical edge they can overshoot
        # the physical limit R = 1 by about 1–2 % (σ ≤ 0.1 of the layer thickness); R never exceeds 1
        if gradient:
            dR[:, R > 1.0] = 0.0                            # where R is held at 1, thickness changes nothing
        R = np.minimum(R, 1.0)
    return (R, dR) if gradient else R


# ==============================================================================
# METHOD 2.1: the neutron reflectivity
# ==============================================================================
def neutron_reflectivity(potentials, thicknesses, q, roughness=None, gradient=False):
    """
    Specular neutron reflectivity R(q) of the stack (Parratt recursion).
    kz² = (q/2)² − KZ2_PER_UEV·V,   r = (kz_upper − kz_lower) / (kz_upper + kz_lower).
    roughness: the third result of build_stack (None for a graded stack).
    gradient=True: returns (R, dR/dd) with dR/dd[layer, q] for every layer, top first (see parratt).
    """
    q = np.asarray(q, dtype=float)
    return parratt(potentials, thicknesses,
                   kz_of=lambda V: np.sqrt((q / 2.0) ** 2 - KZ2_PER_UEV * V + 0j),
                   fresnel=lambda ku, kl, vu, vl: (ku - kl) / (ku + kl),
                   roughness=roughness, gradient=gradient)


# ==============================================================================
# METHOD 2.2: the X-ray reflectivity
# ==============================================================================
def xray_reflectivity(epsilons, thicknesses, q, wavelength, polarization="s", roughness=None):
    """
    Specular X-ray reflectivity R(q) of the stack — METHOD 2.1 with the potentials replaced by the
    dielectric permittivities, following Svechnikov, J. Appl. Cryst. 53 (2020), Eq. (1):

        χ_j = k·(ε_j − cos²φ)^½      z component of the wave number in medium j
        k = 2π/λ,  φ = glancing angle,  q = 2k·sin φ  (so cos²φ = 1 − (q/2k)²)

    r_j is the Fresnel coefficient of boundary j / j+1:
        s-polarization:  r_j = (χ_j − χ_j+1) / (χ_j + χ_j+1)
        p-polarization:  r_j = (ε_j+1·χ_j − ε_j·χ_j+1) / (ε_j+1·χ_j + ε_j·χ_j+1)
    (Since (q/2)² = k² sin²φ, χ_j² = (q/2)² − k²(1 − ε_j): the neutron formula with K·V replaced by k²(1 − ε).)
    roughness: the third result of build_stack (None for a graded stack).
    """
    q = np.asarray(q, dtype=float)
    k = 2.0 * np.pi / wavelength
    cos2_phi = 1.0 - (q / (2.0 * k)) ** 2
    if polarization == "p":
        fresnel = lambda cu, cl, eu, el: (el * cu - eu * cl) / (el * cu + eu * cl)
    else:
        fresnel = lambda cu, cl, eu, el: (cu - cl) / (cu + cl)
    return parratt(epsilons, thicknesses, kz_of=lambda eps: k * np.sqrt(eps - cos2_phi + 0j),
                   fresnel=fresnel, roughness=roughness)


# ==============================================================================
# Small helpers used by the plots and the optimizer
# ==============================================================================
def critical_q(potential):
    """Critical momentum transfer q_c (Å⁻¹) of a material with the given potential (µeV)."""
    return 2.0 * np.sqrt(KZ2_PER_UEV * max(potential, 0.0))


def q_grid(q_top, q_min, q_max_factor, points):
    """q values used everywhere (plots and optimizer): q_min … q_max_factor · q_top, q_top = m·q_c."""
    return np.linspace(q_min, q_max_factor * q_top, int(points))


def mean_reflectivity(R, q, q_top):
    """⟨R⟩: mean reflectivity of the points with q ≤ q_top (nan if there are none)."""
    inside = R[q <= q_top]
    return float(np.mean(inside)) if inside.size else float("nan")


# ==============================================================================
# Neutron beam: energy E, wave vector k = p/ħ, wavelength, speed, glancing angle
# ==============================================================================
def energy_from_k(k):
    """E (meV) of a neutron with wave vector k (Å⁻¹)."""
    return HBAR2_2M * k**2


def k_from_energy(E):
    """k (Å⁻¹) of a neutron with energy E (meV)."""
    return np.sqrt(E / HBAR2_2M)


def glancing_angle(q, k):
    """Glancing angle θ (degrees) at which momentum transfer q is reached:  q = 2·k·sin θ."""
    return np.degrees(np.arcsin(np.clip(np.asarray(q) / (2.0 * k), -1.0, 1.0)))


def q_from_angle(theta_deg, k):
    """Momentum transfer q (Å⁻¹) at glancing angle θ (degrees)."""
    return 2.0 * k * np.sin(np.radians(np.asarray(theta_deg)))


def beam_footprint_factor(q, k, beam_fwhm, sample_length, smoothing=0.5, *,
                          wings_width=0.25, wings_intensity=0.0, sample_x=0.0, sample_z=0.0):
    """Fraction of the incident beam intercepted in a specular scan, using Multifitting's beam profile.

    The beam FWHM, wing width, sample length along the beam, and sample offsets are in mm.
    Smoothing 0 gives a rectangular beam. A zero beam width or sample length disables the correction.
    """
    q = np.asarray(q, dtype=float)
    eps = np.finfo(float).eps
    if beam_fwhm <= eps or sample_length <= eps:
        return np.ones_like(q)

    # The main beam is a product of two tanh edges. Its half-maximum at x = FWHM/2
    # sets the dimensionless steepness a via cosh(a) = 2 + cosh(2*b), with b = 1/smoothing.
    if smoothing > eps:
        b = 1.0 / smoothing
        a = math.acosh(2.0 + math.cosh(2.0 * b)) if b <= 20.0 else 2.0 * b
        smooth_denominator = 2.0 * a * math.tanh(b)
        bound = 0.7 + 7.0 * smoothing

    def integrated_intensity(x):
        if smoothing <= eps:
            main = np.clip(x + beam_fwhm / 2.0, 0.0, beam_fwhm)
        else:
            u = a * np.clip(x / beam_fwhm, -bound, bound)
            # logaddexp(u, -u) is log(2*cosh(u)) without overflow.
            log_ratio = np.logaddexp(b + u, -b - u) - np.logaddexp(b - u, u - b)
            main = beam_fwhm * (0.5 + log_ratio / smooth_denominator)
        if wings_width > eps and wings_intensity > eps:
            wings = np.clip(x + wings_width / 2.0, 0.0, wings_width)
            return (1.0 - wings_intensity) * main + wings_intensity * wings
        return main

    extent = 10.0 * max(beam_fwhm, wings_width)
    integral_left, integral_right = integrated_intensity(-extent), integrated_intensity(extent)
    total = integral_right - integral_left
    if total <= eps:
        return np.ones_like(q)

    sin_theta = np.clip(q / (2.0 * k), 0.0, 1.0)
    centre = sample_x * sin_theta + sample_z * np.sqrt(1.0 - sin_theta**2)
    half_span = sample_length * sin_theta / 2.0
    captured = integrated_intensity(centre + half_span) - integrated_intensity(centre - half_span)
    # Multifitting treats a sample at exactly zero angle as a shutter at height sample_z.
    captured = np.where(sin_theta > eps, captured, integral_right - integrated_intensity(sample_z))
    return np.clip(captured / total, 0.0, 1.0)


# ==============================================================================
# X-ray beam: photon energy <-> wavelength, critical angle of a material
# ==============================================================================
def xray_wavelength(E_keV):
    """λ (Å) of a photon with energy E (keV)."""
    return HC_KEV_A / E_keV


def xray_energy(wavelength):
    """E (keV) of a photon with wavelength λ (Å)."""
    return HC_KEV_A / wavelength


def xray_critical_q(epsilon, wavelength):
    """q_c (Å⁻¹) of total external reflection for X-rays: sin²φ_c = 1 − Re ε."""
    return 4.0 * np.pi / wavelength * np.sqrt(max(1.0 - complex(epsilon).real, 0.0))
