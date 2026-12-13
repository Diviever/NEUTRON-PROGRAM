"""
optimizer.py — supermirror optimizer (no GUI code)

    reference_for_m(m)        typical layer count and reflectivity of real supermirrors
    hayter_mook_start(...)    optional start profile for the materials
    GradientDescent           changes material.poly IN PLACE to raise ⟨R⟩ on 0 … m·q_c (few parameters)
    ArrayDescent              changes material.user IN PLACE: the thickness of every single layer is a parameter;
                              exact gradient of ⟨R⟩ for all of them from one extra pass (calculation.parratt)
    StackDescent              fits shared blocks of periods, with a thickness per material and block
    group_thicknesses(d, %)   layers of nearly the same thickness -> one common thickness (their median)
    optimize(...)             the full search: gradient descent at N, then larger N, until ⟨R⟩ ≥ target

Every structure is evaluated with calculation.build_stack() and calculation.neutron_reflectivity().
"""
from copy import copy
import math

import numpy as np

from calculation import (Interface, build_stack, neutron_reflectivity, mean_reflectivity, critical_q,
                         thickness_drift_offsets)


# ==============================================================================
# Reference values of real supermirrors (start values of the editable table in the app)
# ==============================================================================
#            m   total layers  R_low  R_high
M_REFERENCE = [
    [1.0,      1,  0.98, 1.00],     # plain Ni mirror (assumed anchor)
    [2.0,    150,  0.92, 0.95],
    [3.0,    400,  0.88, 0.91],
    [4.0,   1000,  0.80, 0.85],
    [6.0,   4000,  0.65, 0.72],
    [7.0,   8000,  0.55, 0.60],
]


def reference_for_m(m, table):
    """(total layers, R_low, R_high) for any m from `table` (rows m, layers, R_low, R_high, sorted by m):
    interpolated inside the table, the last segment continued above it."""
    ms, layers, r_low, r_high = (np.array(col, dtype=float) for col in zip(*table))
    if m <= ms[-1]:
        n_layers = np.exp(np.interp(np.log(m), np.log(ms), np.log(layers)))
        return float(n_layers), float(np.interp(m, ms, r_low)), float(np.interp(m, ms, r_high))
    # beyond the table: continue the last segment
    slope = np.log(layers[-1] / layers[-2]) / np.log(ms[-1] / ms[-2])
    n_layers = layers[-1] * (m / ms[-1]) ** slope
    lo = r_low[-1] + (r_low[-1] - r_low[-2]) / (ms[-1] - ms[-2]) * (m - ms[-1])
    hi = r_high[-1] + (r_high[-1] - r_high[-2]) / (ms[-1] - ms[-2]) * (m - ms[-1])
    return float(n_layers), max(float(lo), 0.0), max(float(hi), 0.0)


# ==============================================================================
# Optional start profile
# ==============================================================================
def hayter_mook_start(materials, m, q_c):
    """
    Puts every material into poly mode with a Hayter–Mook-type thickness law (degree is kept).

    The bilayer at position t reflects at q(t), with q⁴ spread evenly between
    (m·q_c)⁴ at the substrate (t = 0) and q_c⁴ at the vacuum side (t = 1).
    Bragg condition with refraction:  Λ(t) = 2π / sqrt(q(t)² − q_c,avg²),
    q_c,avg from the mean potential. Λ is shared equally between the materials,
    and the curve is fitted by each material's polynomial (least squares).
    """
    t = np.linspace(0.0, 1.0, 200)
    q_t = (q_c**4 + (1.0 - t) * ((m * q_c)**4 - q_c**4)) ** 0.25
    q_c_avg = critical_q(np.mean([mat.potential for mat in materials]))
    bilayer = 2.0 * np.pi / np.sqrt(np.maximum(q_t**2 - q_c_avg**2, 1e-10))
    for mat in materials:
        mat.poly = np.polynomial.polynomial.polyfit(t, bilayer / len(materials), len(mat.poly) - 1)
        mat.mode = "poly"


# ==============================================================================
# Gradient descent (Adam) on the polynomial coefficients
# ==============================================================================
class GradientDescent:
    """
    Minimizes   loss = 1 − ⟨R⟩ + penalty_weight · (penalty for layers thinner than d_min)
    over all coefficients material.poly of all materials.

    The materials are changed IN PLACE — they are the same objects the GUI shows.
    Adam: every coefficient moves about `step` Å per iteration in the direction of its
    smoothed gradient, whatever the size of that gradient.
    """

    def __init__(self, materials, N, ambient, substrate, interface, q, q_top,
                 step, step_decay, d_min, penalty_weight, h, beta1, beta2, **unused):
        self.materials = materials
        self.N = N
        self.ambient, self.substrate = ambient, substrate   # Material objects above and below the stack
        self.interface = interface            # calculation.Interface: how the layers are joined
        self.q, self.q_top = q, q_top
        self.step = step                      # Å, Adam step size ...
        self.step_decay = step_decay          # ... shrinking as step / (1 + iteration / step_decay)
        self.d_min = d_min                    # Å, thinner layers are penalized
        self.penalty_weight = penalty_weight  # weight of that penalty in the loss
        self.h = h                            # Å, coefficient change used to measure the gradient
        self.beta1, self.beta2 = beta1, beta2 # Adam memory of the gradient and of its square
        self.mean_R = 0.0                     # ⟨R⟩ of the last evaluated structure
        self.set_N(N)

    name = "polynomial coefficients"

    def prepare(self):
        """Convert each material to a polynomial before optimizing its coefficients."""
        for mat in self.materials:
            if mat.mode != "poly":
                mat.switch_to_poly(self.N)

    def snapshot(self):
        return [mat.poly.copy() for mat in self.materials]

    def restore(self, saved):
        for mat, poly in zip(self.materials, saved):
            mat.poly = poly

    def set_N(self, N):
        """New number of repeats; the Adam memory starts again from zero."""
        self.N = N
        self.iteration = 0
        self.avg_grad = [np.zeros_like(mat.poly) for mat in self.materials]
        self.avg_grad_sq = [np.zeros_like(mat.poly) for mat in self.materials]

    def loss(self):
        """Evaluate the current materials (METHOD 1 + METHOD 2) and return the loss. Also sets self.mean_R."""
        potentials, thicknesses, roughness = build_stack(self.materials, self.N, self.ambient, self.substrate,
                                                         self.interface)
        R = neutron_reflectivity(potentials, thicknesses, self.q, roughness)
        self.mean_R = mean_reflectivity(R, self.q, self.q_top)

        too_thin = 0.0
        if self.d_min > 0:
            t = np.linspace(0.0, 1.0, self.N)
            for mat in self.materials:
                too_thin += np.mean(np.clip(self.d_min - mat.thickness(t), 0.0, None) ** 2) / self.d_min**2
        return 1.0 - self.mean_R + self.penalty_weight * too_thin

    def gradient(self, material, loss_now):
        """d(loss)/d(coefficient) for every coefficient of one material (forward difference)."""
        grad = np.zeros_like(material.poly)
        for k in range(len(material.poly)):
            old = material.poly[k]
            material.poly[k] = old + self.h
            grad[k] = (self.loss() - loss_now) / self.h
            material.poly[k] = old
        return grad

    def make_step(self, loss_now):
        """One Adam step. loss_now = self.loss() of the current coefficients."""
        mean_R = self.mean_R                                   # gradient() overwrites it
        grads = [self.gradient(mat, loss_now) for mat in self.materials]
        self.mean_R = mean_R

        self.iteration += 1
        step = self.step / (1.0 + self.iteration / self.step_decay)
        b1, b2 = self.beta1, self.beta2
        for mat, grad, avg, avg_sq in zip(self.materials, grads, self.avg_grad, self.avg_grad_sq):
            avg[:] = b1 * avg + (1 - b1) * grad                # smoothed gradient
            avg_sq[:] = b2 * avg_sq + (1 - b2) * grad**2       # smoothed squared gradient
            avg_hat = avg / (1 - b1**self.iteration)           # bias correction of the first steps
            avg_sq_hat = avg_sq / (1 - b2**self.iteration)
            mat.poly -= step * avg_hat / (np.sqrt(avg_sq_hat) + 1e-12)


# ==============================================================================
# Groups of layers with nearly the same thickness
# ==============================================================================
def group_thicknesses(d, handicap_percent):
    """
    Walks along the array d: the first layer opens a group, every following layer whose thickness differs
    from the first one by less than handicap_percent % of the first one joins it. All layers of the group get
    the median thickness of the group, and the first layer that did not fit opens the next group.
    handicap_percent = 0 leaves d unchanged.
    """
    d = np.array(d, dtype=float)
    if handicap_percent <= 0:
        return d
    first = 0
    while first < d.size:
        limit = handicap_percent / 100.0 * d[first]
        last = first + 1
        while last < d.size and abs(d[last] - d[first]) < limit:
            last += 1
        d[first:last] = np.median(d[first:last])
        first = last
    return d


def count_groups(d):
    """Number of different thicknesses in d (runs of equal neighbouring values count once)."""
    d = np.asarray(d, dtype=float)
    return int(1 + np.count_nonzero(np.diff(d))) if d.size else 0


# ==============================================================================
# Gradient descent (Adam) on the thickness of every layer (user-determined arrays)
# ==============================================================================
class ArrayDescent:
    """
    Minimizes   loss = 1 − ⟨R⟩ + penalty_weight · (penalty for layers thinner than d_min)
    over every element of material.user — the thickness of each material in each period (top period first).

    The gradient of ⟨R⟩ with respect to all N·(number of materials) thicknesses comes from one extra pass
    through the Parratt recursion (neutron_reflectivity(..., gradient=True)), so one iteration costs about two
    reflectivity calculations however many layers there are. The polynomial route needs one calculation per
    coefficient instead, but has far fewer parameters; here every layer can move on its own.

    The roughness is taken by the "factor" method (sharp layers × roughness factors): the gradient is exact
    for it. Thicknesses never go below d_floor, so no layer disappears from the stack during the search.
    Thickness errors (Interface.thickness_error) are included: the real layer is ideal × (1 + e).

    sort_layers = True: after every step each material's thicknesses are sorted, thinnest next to the substrate
    and thickest at the top (the supermirror order); the Adam memory of every value moves with it.
    group_handicap (%) > 0: evaluate a grouped copy of the individual thicknesses for the target and the
    final result. Adam continues updating the individual thicknesses so a group can split over several steps.
    """
    name = "thickness of every layer"

    def __init__(self, materials, N, ambient, substrate, interface, q, q_top,
                 step, step_decay, d_min, penalty_weight, beta1, beta2, d_floor=1.0, sort_layers=True, group_handicap=0.0, **unused):
        self.materials = materials
        self.sort_layers = sort_layers
        self.group_handicap = group_handicap                # %
        self.ambient, self.substrate = ambient, substrate
        self.interface = Interface(method="factor", slice_thickness=interface.slice_thickness, chaos=interface.chaos,
                                   seed=interface.seed, thickness_error=interface.thickness_error,
                                   error_shape=interface.error_shape)
        self.q, self.q_top = q, q_top
        self.inside = q <= q_top                             # the q values of ⟨R⟩
        self.step, self.step_decay = step, step_decay
        self.d_min, self.penalty_weight = d_min, penalty_weight
        self.beta1, self.beta2 = beta1, beta2
        self.d_floor = d_floor                               # Å, smallest thickness allowed
        self.mean_R = 0.0
        self.N = N

    def prepare(self):
        """Nothing to convert: set_N() puts every material into user mode with N values."""

    def snapshot(self):
        return [mat.user.copy() for mat in self.materials]

    def restore(self, saved):
        for mat, user in zip(self.materials, saved):
            mat.user = user

    def set_N(self, N):
        """N periods: every material gets its thickness array for N periods (a user array of another length,
        a linear or polynomial law are sampled / interpolated); the Adam memory starts again from zero."""
        for mat in self.materials:
            values = mat.thicknesses(N)
            mat.user = np.maximum(values, self.d_floor)
            if self.sort_layers:
                mat.user = np.sort(mat.user)[::-1]            # top period first: thickest on top
            mat.mode = "user"
        self.N = N
        self.iteration = 0
        self.avg_grad = [np.zeros(N) for _ in self.materials]
        self.avg_grad_sq = [np.zeros(N) for _ in self.materials]

    def loss_and_gradient(self):
        """Loss of the current arrays and its gradient for every element (list: one array of N per material)."""
        potentials, thicknesses, roughness = build_stack(self.materials, self.N, self.ambient, self.substrate,
                                                         self.interface)
        R, dR = neutron_reflectivity(potentials, thicknesses, self.q, roughness, gradient=True)
        self.mean_R = mean_reflectivity(R, self.q, self.q_top)
        d_mean_R = dR[:, self.inside].mean(axis=1)           # d⟨R⟩/d(real thickness), layers top first
        offsets = thickness_drift_offsets(self.materials, self.N).ravel()
        factors = np.maximum(0.0, self.interface.thickness_factors(d_mean_R.size, offsets))
        d_mean_R *= factors
        per_material = d_mean_R.reshape(self.N, len(self.materials))           # period, material

        loss = 1.0 - self.mean_R
        grads = []
        for m, mat in enumerate(self.materials):
            grad = -per_material[:, m]
            if self.d_min > 0:
                short = np.clip(self.d_min - mat.user, 0.0, None)
                loss += self.penalty_weight * np.mean(short**2) / self.d_min**2
                grad = grad - self.penalty_weight * 2.0 * short / (self.N * self.d_min**2)
            grads.append(grad)
        return loss, grads

    def loss(self):
        return self.loss_and_gradient()[0]

    def grouped_result(self):
        """Reflectivity and thickness arrays of the grouped candidate, leaving Adam's arrays intact."""
        materials = [copy(mat) for mat in self.materials]
        for mat in materials:
            mat.user = group_thicknesses(mat.user, self.group_handicap)
        potentials, thicknesses, roughness = build_stack(materials, self.N, self.ambient, self.substrate,
                                                         self.interface)
        R = neutron_reflectivity(potentials, thicknesses, self.q, roughness)
        return mean_reflectivity(R, self.q, self.q_top), [mat.user for mat in materials]

    def make_step(self, loss_now=None):
        """One Adam step on all thicknesses."""
        mean_R = self.mean_R
        _, grads = self.loss_and_gradient()
        self.mean_R = mean_R
        self.iteration += 1
        step = self.step / (1.0 + self.iteration / self.step_decay)
        b1, b2 = self.beta1, self.beta2
        for mat, grad, avg, avg_sq in zip(self.materials, grads, self.avg_grad, self.avg_grad_sq):
            avg[:] = b1 * avg + (1 - b1) * grad
            avg_sq[:] = b2 * avg_sq + (1 - b2) * grad**2
            avg_hat = avg / (1 - b1**self.iteration)
            avg_sq_hat = avg_sq / (1 - b2**self.iteration)
            mat.user = np.maximum(mat.user - step * avg_hat / (np.sqrt(avg_sq_hat) + 1e-12), self.d_floor)
            if self.sort_layers:
                order = np.argsort(-mat.user, kind="stable")  # thickest first = top; thinnest at the substrate
                mat.user = mat.user[order]
                avg[:] = avg[order]
                avg_sq[:] = avg_sq[order]


# ==============================================================================
# Thickness search with shared stack boundaries
# ==============================================================================
def project_decreasing(values, weights=None):
    """
    Weighted Euclidean projection of `values` onto the non-increasing cone y[0] ≥ y[1] ≥ … ≥ y[K−1]
    using the Pool Adjacent Violators Algorithm (PAVA) in O(K) time.
    """
    values = np.asarray(values, dtype=float)
    n = values.size
    if n <= 1:
        return values.copy()
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)

    blocks = []                                               # [start, end, weighted_sum, total_weight]
    for i in range(n):
        blocks.append([i, i + 1, float(values[i] * w[i]), float(w[i])])
        while len(blocks) >= 2:
            prev, curr = blocks[-2], blocks[-1]
            if prev[2] / prev[3] < curr[2] / curr[3]:
                prev[1] = curr[1]
                prev[2] += curr[2]
                prev[3] += curr[3]
                blocks.pop()
            else:
                break

    out = np.empty(n, dtype=float)
    for start, end, wsum, wtot in blocks:
        out[start:end] = wsum / wtot
    return out


def scale_stack_counts(counts, total):
    """Scale positive integer period counts to sum to `total` (each ≥ 1), preserving proportions."""
    counts = np.asarray(counts, dtype=float)
    n_stacks = counts.size
    if total <= n_stacks:
        return np.ones(total, dtype=int)
    weights = np.maximum(counts, 0.0)
    if weights.sum() <= 0:
        weights = np.ones(n_stacks)
    raw = weights / weights.sum() * total
    floored = np.maximum(np.floor(raw).astype(int), 1)
    diff = int(total) - int(floored.sum())
    if diff > 0:
        remainder = raw - floored
        for i in np.argsort(-remainder)[:diff]:
            floored[i] += 1
    elif diff < 0:
        remainder = raw - floored
        need = -diff
        for i in np.argsort(remainder):
            if need <= 0:
                break
            take = min(need, int(floored[i]) - 1)
            floored[i] -= take
            need -= take
    return floored


class StackDescent:
    """One width per material per stack. Factor gradients are summed over the layers of each stack.

    For the slices method, probe the complete stack widths by finite differences. Both methods
    score the same realizations as the displayed mean, reusing their seeds at every evaluation.
    With sort_layers enabled, complete stacks are ordered by period thickness (thickest at the top)
    and each material's widths are projected onto a non-increasing sequence so no material inverts
    across shared stack boundaries.
    """

    name = "thickness per stack"

    def __init__(self, materials, N, ambient, substrate, interface, q, q_top, *, step, step_decay,
                 d_min, penalty_weight, h, beta1, beta2, current_N=None, realizations=1,
                 sort_layers=True, **unused):
        self.materials = materials
        self.sort_layers = sort_layers
        self.ambient, self.substrate = ambient, substrate
        self.q = q[q <= q_top]
        self.interfaces = [copy(interface) for _ in range(realizations)]
        for offset, realization in enumerate(self.interfaces):
            realization.seed += offset
        self.factor = interface.method == "factor"
        self.step, self.step_decay = step, step_decay
        self.d_min, self.penalty_weight, self.h = d_min, penalty_weight, h
        self.beta1, self.beta2 = beta1, beta2
        self.N = N
        self.mean_R = 0.0
        initial = []
        for material in materials:
            values = material.thicknesses(N if current_N is None else current_N)
            present = values[values > 0]
            initial.append(max(1.0, float(present.mean()) if present.size else 0.0))
        self.initial_widths = np.array(initial)[:, None]

    def _apply_widths(self, widths):
        for material, row in zip(self.materials, widths):
            material.stack = tuple((int(count), float(width)) for count, width in zip(self.counts, row))
            material.mode = "stack"

    def _apply_partition(self):
        if self.sort_layers:
            order = np.argsort(-self.widths.sum(axis=0), kind="stable")
            self.counts = self.counts[order]
            self.widths = self.widths[:, order]
            self.avg_grad = self.avg_grad[:, order]
            self.avg_grad_sq = self.avg_grad_sq[:, order]
            for m in range(self.widths.shape[0]):
                self.widths[m] = project_decreasing(self.widths[m], self.counts)
        self.starts = np.cumsum(self.counts) - self.counts
        self._apply_widths(self.widths)

    def set_partition(self, N, saved=None):
        """Scale a previous partition to a larger N, retaining its optimized per-layer widths."""
        if saved is None:
            counts, widths = np.array([N], dtype=int), self.initial_widths.copy()
        else:
            counts, widths = saved
            counts = scale_stack_counts(counts, N)
            widths = widths[:, :counts.size].copy()
        self.N, self.counts, self.widths = int(N), counts, widths
        self.iteration = 0
        self.avg_grad = np.zeros_like(widths)
        self.avg_grad_sq = np.zeros_like(widths)
        self._apply_partition()

    def init_fixed_partition(self, N, n_stacks):
        """Initialize K = min(n_stacks, N) Bragg-spaced stacks covering the target q range."""
        N = int(N)
        k = max(1, min(int(n_stacks), N))
        n_materials = len(self.materials)
        q_c_avg = critical_q(float(np.mean([mat.potential for mat in self.materials])))
        q_c_sub = critical_q(self.substrate.potential)
        q_min = float(self.q[0]) if self.q.size else 0.001
        q_top = float(self.q[-1]) if self.q.size else max(q_min * 2.0, 0.04)
        q_lo = max(max(q_c_avg, q_c_sub) * 1.08, q_min)
        q_hi = max(q_top, q_lo * 1.05)

        edges = np.linspace(q_lo, q_hi, k + 1)
        q_centers = 0.5 * (edges[:-1] + edges[1:])
        weights = np.maximum(edges[1:] ** 4 - edges[:-1] ** 4, 1e-12)
        counts = scale_stack_counts(weights, N)
        periods = 2.0 * np.pi / np.sqrt(np.maximum(q_centers**2 - q_c_avg**2, 1e-10))
        widths = np.maximum(1.0, np.repeat((periods / n_materials)[None, :], n_materials, axis=0))
        self.set_partition(N, (counts, widths))

    def snapshot(self):
        return self.counts.copy(), self.widths.copy()

    def split(self, saved):
        """Bisect the longest stack without changing the thickness of any layer at the split."""
        counts, widths = saved
        index = int(np.argmax(counts))
        first = counts[index] // 2
        split_counts = np.insert(counts, index + 1, counts[index] - first)
        split_counts[index] = first
        self.set_partition(self.N, (split_counts, np.insert(widths, index + 1, widths[:, index], axis=1)))

    def _loss_for_counts(self, counts):
        """Evaluate loss = 1 − ⟨R⟩ + thin-layer penalty for a candidate period partition."""
        old_counts, old_starts = self.counts, self.starts
        self.counts = counts
        self.starts = np.cumsum(counts) - counts
        self._apply_widths(self.widths)
        try:
            mean_R = self.reflectance(gradient=False)
        finally:
            self.counts, self.starts = old_counts, old_starts
            self._apply_widths(self.widths)
        loss = 1.0 - mean_R
        if self.d_min > 0:
            short = np.clip(self.d_min - self.widths, 0.0, None)
            loss += self.penalty_weight * float(np.sum(short**2 * counts[None, :])) / (self.N * self.d_min**2)
        return loss

    def rebalance_counts(self):
        """Try transferring periods between stacks while keeping sum(counts) = N and every count ≥ 1."""
        n_stacks = self.counts.size
        if n_stacks <= 1 or self.N <= n_stacks:
            return False
        best_counts = self.counts.copy()
        best_loss = self._loss_for_counts(best_counts)

        coarse = max(1, int(round(self.N / (6 * n_stacks) / (1.0 + self.iteration / 35.0))))
        deltas = [coarse, 1] if coarse > 1 else [1]

        pairs = []
        for s in range(n_stacks - 1):
            pairs.append((s, s + 1))
            pairs.append((s + 1, s))
        if n_stacks >= 3:
            largest, smallest = int(np.argmax(best_counts)), int(np.argmin(best_counts))
            if abs(largest - smallest) > 1:
                pairs.append((largest, smallest))
                pairs.append((smallest, largest))

        for delta in deltas:
            best_move = None
            for src, dst in pairs:
                if best_counts[src] - delta < 1:
                    continue
                cand = best_counts.copy()
                cand[src] -= delta
                cand[dst] += delta
                cand_loss = self._loss_for_counts(cand)
                if cand_loss < best_loss - 1e-6:
                    best_loss = cand_loss
                    best_move = cand
            if best_move is not None:
                best_counts = best_move
                break

        if not np.array_equal(best_counts, self.counts):
            self.counts = best_counts
            self._apply_partition()
            return True
        return False

    def reflectance(self, gradient=False):
        mean = 0.0
        layer_gradient = np.zeros((self.N, len(self.materials))) if gradient else None
        if gradient:
            offsets = thickness_drift_offsets(self.materials, self.N).ravel()
        for interface in self.interfaces:
            values, thicknesses, roughness = build_stack(self.materials, self.N, self.ambient,
                                                         self.substrate, interface)
            if gradient:
                R, dR = neutron_reflectivity(values, thicknesses, self.q, roughness, gradient=True)
                factors = np.maximum(0.0, interface.thickness_factors(dR.shape[0], offsets))
                nominal_gradient = dR.mean(axis=1) * factors
                layer_gradient += nominal_gradient.reshape(layer_gradient.shape)
            else:
                R = neutron_reflectivity(values, thicknesses, self.q, roughness)
            mean += float(R.mean())
        if gradient:
            self.gradient = -np.add.reduceat(layer_gradient, self.starts, axis=0).T / len(self.interfaces)
        return mean / len(self.interfaces)

    def make_step(self):
        if self.factor:
            grad = self.gradient
        else:
            grad = np.empty_like(self.widths)
            probe = self.widths.copy()
            try:
                for index in np.ndindex(probe.shape):
                    probe[index] += self.h
                    self._apply_widths(probe)
                    grad[index] = (self.mean_R - self.reflectance()) / self.h
                    probe[index] = self.widths[index]
            finally:
                self._apply_widths(self.widths)
        if self.d_min > 0:
            short = np.clip(self.d_min - self.widths, 0.0, None)
            grad = grad - (2.0 * self.penalty_weight / self.d_min**2) * short * (self.counts / self.N)
        self.iteration += 1
        self.avg_grad = self.beta1 * self.avg_grad + (1 - self.beta1) * grad
        self.avg_grad_sq = self.beta2 * self.avg_grad_sq + (1 - self.beta2) * grad**2
        avg = self.avg_grad / (1 - self.beta1**self.iteration)
        avg_sq = self.avg_grad_sq / (1 - self.beta2**self.iteration)
        step = self.step / (1.0 + self.iteration / self.step_decay)
        self.widths = np.maximum(1.0, self.widths - step * avg / (np.sqrt(avg_sq) + 1e-12))
        self._apply_partition()


def optimize_fixed_stacks(gd, target, N_start, N_max, growth, max_iter, patience, min_gain, on_step, n_stacks):
    """Optimize a multi-stack mirror with a fixed number of periodic stacks at each N."""
    N = N_start
    saved = None
    rebalance_every = 6 if gd.factor else 10
    while True:
        target_k = max(1, min(int(n_stacks), N))
        if saved is None or saved[0].size != target_k:
            gd.init_fixed_partition(N, target_k)
        else:
            gd.set_partition(N, saved)

        best_R, best = -math.inf, gd.snapshot()
        last_gain, no_gain = -math.inf, 0
        for iteration in range(1, max_iter + 1):
            gd.mean_R = gd.reflectance(gradient=gd.factor)
            if gd.mean_R > best_R:
                best_R, best = gd.mean_R, gd.snapshot()
            if not on_step(N, iteration, gd.mean_R, best_R):
                gd.set_partition(N, best)
                gd.mean_R = best_R
                return "stopped"
            if gd.mean_R >= target:
                return "success"
            if gd.mean_R > last_gain + min_gain:
                last_gain, no_gain = gd.mean_R, 0
            else:
                no_gain += 1
            if no_gain >= patience or iteration == max_iter:
                break
            gd.make_step()
            if gd.iteration % rebalance_every == 0:
                gd.rebalance_counts()
        if N >= N_max:
            gd.set_partition(N, best)
            gd.mean_R = best_R
            return "n_max"
        saved = best
        N = min(N_max, max(N + 1, math.ceil(N * growth)))


def optimize_stacks(gd, target, N_start, N_max, growth, max_iter, patience, min_gain, on_step,
                    max_stacks, fixed_stacks=False):
    """Try increasing stack counts at each N, or keep a fixed stack count when fixed_stacks is True."""
    if fixed_stacks:
        return optimize_fixed_stacks(gd, target, N_start, N_max, growth, max_iter, patience, min_gain,
                                     on_step, max_stacks)
    N = N_start
    previous = {}
    while True:
        best_R, best = -math.inf, None
        seeds = {}
        iteration = 0
        # Reserve a starting evaluation and at least one update per partition when possible.
        stack_limit = min(N, max_stacks, max(1, max_iter // 2))
        for count in range(1, stack_limit + 1):
            if count == 1 or count in previous:
                gd.set_partition(N, previous.get(count))
            else:
                gd.split(seeds[count - 1])

            budget = (max_iter - iteration) // (stack_limit - count + 1)
            partition_R, partition = -math.inf, gd.snapshot()
            last_gain, no_gain = -math.inf, 0
            for step in range(budget):
                iteration += 1
                gd.mean_R = gd.reflectance(gradient=gd.factor)
                if gd.mean_R > partition_R:
                    partition_R, partition = gd.mean_R, gd.snapshot()
                if best is None or partition_R > best_R:
                    best_R, best = partition_R, partition
                if not on_step(N, iteration, gd.mean_R, best_R):
                    gd.set_partition(N, best)
                    gd.mean_R = best_R
                    return "stopped"
                if gd.mean_R >= target:
                    return "success"
                if gd.mean_R > last_gain + min_gain:
                    last_gain, no_gain = gd.mean_R, 0
                else:
                    no_gain += 1
                if no_gain >= patience or step + 1 == budget:
                    break
                gd.make_step()
            seeds[count] = partition
        if N >= N_max:
            gd.set_partition(N, best)
            gd.mean_R = best_R
            return "n_max"
        previous = seeds
        N = min(N_max, max(N + 1, math.ceil(N * growth)))


# ==============================================================================
# The full search for polynomial and individual-layer widths
# ==============================================================================
def optimize(gd, target, N_start, N_max, growth, max_iter, patience, min_gain, on_step, *,
             max_stacks=8, fixed_stacks=False):
    """
    gd: GradientDescent (polynomial coefficients), ArrayDescent (every layer thickness),
    or StackDescent (try up to max_stacks separate thickness groups, or keep a fixed stack count).
    0. gd.prepare(): GradientDescent turns linear / user thicknesses into polynomials; ArrayDescent
       turns every material into a thickness array of N values (in set_N).
    1. Gradient descent at the current N until ⟨R⟩ ≥ target (done), or until ⟨R⟩ has not
       improved by more than min_gain for `patience` iterations, or max_iter iterations are used.
    2. Otherwise increase N (× growth) and carry the working profile to the new stage.
       Array thicknesses are interpolated to the new N.

    With grouping, the target and reported reflectivity use a grouped copy. Improvements of either
    the grouped or the working structure count toward patience, and the returned structure is grouped.
    on_step(N, iteration, mean_R, best_R) is called every iteration (GUI refresh);
    returning False stops the search.
    Returns "success", "n_max" or "stopped". The result is left in the materials and in gd.N.
    """
    if isinstance(gd, StackDescent):
        return optimize_stacks(gd, target, N_start, N_max, growth, max_iter, patience, min_gain, on_step,
                               max_stacks, fixed_stacks=fixed_stacks)
    gd.prepare()
    gd.set_N(N_start)
    use_groups = isinstance(gd, ArrayDescent) and gd.group_handicap > 0

    while True:
        best_R, best, no_gain = -1.0, None, 0
        best_working_R = -1.0
        status = "next N"
        for iteration in range(1, max_iter + 1):
            loss_now = gd.loss()
            mean_R, grouped = gd.grouped_result() if use_groups else (gd.mean_R, None)
            improved = mean_R > best_R + min_gain
            working_improved = use_groups and gd.mean_R > best_working_R + min_gain
            if improved:
                best_R = mean_R
                best = grouped if use_groups else gd.snapshot()
            if working_improved:
                best_working_R = gd.mean_R
            no_gain = 0 if improved or working_improved else no_gain + 1

            if not on_step(gd.N, iteration, mean_R, best_R):
                status = "stopped"
                break
            if mean_R >= target:
                if use_groups:
                    gd.restore(grouped)
                gd.mean_R = mean_R
                return "success"
            if no_gain >= patience or iteration == max_iter:
                break
            gd.make_step(loss_now)

        next_N = max(gd.N + 1, math.ceil(gd.N * growth))
        if status == "stopped" or next_N > N_max:
            gd.restore(best)
            gd.mean_R = best_R
            return "stopped" if status == "stopped" else "n_max"
        gd.set_N(next_N)
