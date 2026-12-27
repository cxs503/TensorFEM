"""Three-dimensional zero-thickness cohesive interface elements.

Scope of this module
--------------------
The 2-D cohesive face of the library (``tensorfem.cohesive``,
``tensorfem.mixed_mode_cohesive``, ``tensorfem.cohesive_bending``) offers a
material-point law, a two-node normal interface and a complete 2-D three-point
bend simulation.  None of them carries a *three-dimensional* interface element,
so a 3-D crack plane (a delamination, a bonded joint, or an ice/structure
adhesive layer) could not be meshed at all.  This module fills exactly that gap
and nothing more:

* :class:`BKCohesive3DLaw` -- an irreversible, work-conjugate bilinear
  traction--separation law with three separation components
  ``(delta_n, delta_s1, delta_s2)`` and the Benzeggagh--Kenane (BK) mixed-mode
  propagation criterion.  It is the 3-D generalisation of the already verified
  2-D :class:`tensorfem.mixed_mode_cohesive.BenzeggaghKenaneLaw`; with
  ``delta_s2 = 0`` the two agree to machine precision (pinned by
  ``tests/test_cohesive3d.py``).
* :func:`cohesive_hex8_response` -- an 8-node, zero-thickness cohesive element
  (Abaqus ``COH3D8`` topology: nodes 0--3 on one face, nodes 4--7 on the
  opposite face, 2x2 Gauss quadrature on the mid-surface) returning the
  24-component internal force vector and the consistent 24x24 tangent.
* :func:`interface_area` / :func:`assemble_cohesive_interface` -- interface
  area and dense global assembly over a pre-meshed interface patch.
* :meth:`BKCohesive3DLaw.dissipated_energy` -- closed-form dissipated energy
  per unit area (energy balance, R-curve and damage post-processing).

Conventions and limits (read before use)
----------------------------------------
* **Two kinematics, chosen by the ``kinematics`` keyword.**
  ``kinematics="small_strain"`` (default, unchanged since the first release) is
  the original formulation: the mid-surface frame is taken from the *reference*
  coordinates, so ``delta = R_ref (u_top - u_bottom)`` and the internal force is
  ``f = int B^T t dA`` with the analytic tangent ``K = int B^T D B dA``.  It is
  valid only for *infinitesimal* interface rotation (it is exactly objective
  under a rotation that rotates coordinates and displacements together, which is
  a change of frame, but **not** under a finite rigid rotation of the body in a
  fixed frame: a rigid rotation by ``theta`` produces a spurious traction of
  order ``k_s g theta``, see ``docs/cohesive3d-interface-element.md``).
  ``kinematics="corotational"`` removes that restriction: the frame and the
  mid-surface Jacobian are rebuilt from the **current** configuration,
  ``delta = sum_a N_a [ R_cur (x_a^top - x_a^bot) - R_ref (X_a^top - X_a^bot) ]``,
  the traction is integrated over the *reference* area, and both the internal
  force and its exact consistent tangent (including every geometric term, i.e.
  the sensitivity of the local frame to the nodal displacements) are obtained by
  differentiating that discrete force.  Rigid translation and rigid rotation of
  any magnitude then give zero traction (~1e-12 relative), the tangent stays
  symmetric in the elastic regime and matches finite differences in the
  softening regime.  Area change of the interface itself is neglected
  (reference-area quadrature), so the host solids are still assumed
  small-strain.
* **Damage drives on tensile/separation quantities only.**  The effective
  separation is ``a = sqrt(<delta_n>^2 + delta_s1^2 + delta_s2^2)`` with
  ``<.>`` the Macaulay bracket; compression uses the undamaged penalty
  stiffness ``k_n`` and never grows the history variable.  Friction, contact
  and cyclic degradation are out of scope.
* **Quadratic nominal-stress initiation.**  The onset amplitude is chosen so
  that ``(t_n/t_n0)^2 + (t_s/t_s0)^2 = 1`` *exactly* at damage onset, which
  makes the peak traction of a mixed-mode path a closed-form oracle.
* **Energy is exact by construction.**  The failure amplitude
  ``a_f = 2 G_c / (k_w a_0)`` makes the triangular envelope area equal
  ``G_c`` per unit interface area, where ``G_c`` follows BK.  The tests verify
  the dissipated work against ``G_c * A`` analytically integrated through the
  element quadrature.
* **Energy accounting is available per integration point.**  Every response
  carries ``dissipated_energy`` [J/m^2] in closed form
  (:meth:`BKCohesive3DLaw.dissipated_energy`), and the element aggregates it
  into ``diagnostics["dissipated_energy"]`` [J], so an energy balance of a
  nonlinear solution can be checked without integrating the traction history.
  The state function is exact for a fixed mode mix (verified against a
  numerical path integral to ``5e-6``) and uses the *current* direction when
  the mix rotates, which is measured rather than assumed.
* **Unloading is secant to the origin** from the historical maximum opening
  (standard irreversible cohesive practice); the tangent returned during
  unloading includes direction sensitivity for rotating mode mix. The current
  direction envelope is not a thermodynamically irreversible nonproportional
  history law; see issue #1549.

All quantities are SI (m, Pa, J/m^2, N).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "BKCohesive3DLaw",
    "Cohesive3DResponse",
    "cohesive_hex8_quadrature",
    "cohesive_shape_functions",
    "mid_surface_frame",
    "interface_area",
    "cohesive_separations",
    "cohesive_hex8_response",
    "assemble_cohesive_interface",
]


# --------------------------------------------------------------------------- #
# Constitutive law
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Cohesive3DResponse:
    """Local (interface-frame) response of the 3-D cohesive law.

    ``traction`` has shape ``(..., 3)`` with components ``(t_n, t_s1, t_s2)`` in
    the element normal/tangential frame; ``tangent`` has shape ``(..., 3, 3)``
    and is the derivative ``dt/d(delta)`` (unsymmetric for ``k_n != k_s`` in the
    softening branch, which is the exact consistent tangent);
    ``history`` is the updated maximum effective separation;
    ``dissipated_energy`` is the energy dissipated per unit *reference*
    interface area [J/m^2] at the updated state, obtained in closed form from
    the history variable (see :meth:`BKCohesive3DLaw.dissipated_energy`).
    ``damage`` is the secant degradation ``1 - g(a)/a`` in ``[0, 1]``.
    """

    traction: torch.Tensor
    tangent: torch.Tensor
    damage: torch.Tensor
    history: torch.Tensor
    dissipated_energy: torch.Tensor | None = None


class BKCohesive3DLaw:
    """Irreversible bilinear 3-D cohesive law with a BK mixed-mode criterion.

    Parameters
    ----------
    normal_stiffness, shear_stiffness : penalty stiffnesses ``k_n``, ``k_s`` [Pa/m].
    normal_strength, shear_strength : peak tractions ``t_n0``, ``t_s0`` [Pa].
    mode_i_energy, mode_ii_energy : ``G_Ic``, ``G_IIc`` [J/m^2].
    bk_eta : BK exponent ``eta`` in
        ``G_c = G_Ic + (G_IIc - G_Ic) (G_s / (G_n + G_s)) ** eta``.
    """

    def __init__(
        self,
        normal_stiffness: float,
        shear_stiffness: float,
        normal_strength: float,
        shear_strength: float,
        mode_i_energy: float,
        mode_ii_energy: float,
        bk_eta: float = 1.6,
    ):
        values = (
            normal_stiffness,
            shear_stiffness,
            normal_strength,
            shear_strength,
            mode_i_energy,
            mode_ii_energy,
            bk_eta,
        )
        if any(float(v) <= 0.0 for v in values):
            raise ValueError("all cohesive parameters must be positive")
        self.kn = float(normal_stiffness)
        self.ks = float(shear_stiffness)
        self.tn0 = float(normal_strength)
        self.ts0 = float(shear_strength)
        self.gic = float(mode_i_energy)
        self.giic = float(mode_ii_energy)
        self.eta = float(bk_eta)
        # Each pure-mode triangular envelope must be non-degenerate:
        # the failure opening 2 G_c / t_0 has to exceed the onset opening t_0 / k.
        if 2.0 * self.gic / self.tn0 <= self.tn0 / self.kn:
            raise ValueError("G_Ic is too small for the given normal stiffness and strength")
        if 2.0 * self.giic / self.ts0 <= self.ts0 / self.ks:
            raise ValueError("G_IIc is too small for the given shear stiffness and strength")

    # -- closed-form helpers -------------------------------------------------

    @staticmethod
    def _unit_direction(direction: torch.Tensor) -> torch.Tensor:
        norm = torch.linalg.vector_norm(direction, dim=-1, keepdim=True)
        if bool(torch.any(norm <= 0)):
            raise ValueError("separation direction must be nonzero")
        return direction / norm

    def critical_energy(self, direction: torch.Tensor) -> torch.Tensor:
        """BK critical energy for unit direction ``(c_n, c_s1, c_s2)``."""
        c = self._unit_direction(torch.as_tensor(direction))
        cn = torch.clamp(c[..., 0], min=0.0)
        cs2 = c[..., 1] ** 2 + c[..., 2] ** 2
        wn = self.kn * cn**2
        ws = self.ks * cs2
        total = torch.clamp(wn + ws, min=torch.finfo(c.dtype).tiny)
        fraction = ws / total
        return self.gic + (self.giic - self.gic) * fraction**self.eta

    def onset_amplitude(self, direction: torch.Tensor) -> torch.Tensor:
        """Effective opening at quadratic nominal-stress initiation."""
        c = self._unit_direction(torch.as_tensor(direction))
        cn = torch.clamp(c[..., 0], min=0.0)
        cs = torch.sqrt(torch.clamp(c[..., 1] ** 2 + c[..., 2] ** 2, min=0.0))
        dn0 = self.tn0 / self.kn
        ds0 = self.ts0 / self.ks
        return 1.0 / torch.sqrt((cn / dn0) ** 2 + (cs / ds0) ** 2)

    def failure_amplitude(self, direction: torch.Tensor) -> torch.Tensor:
        """Effective opening at complete failure (``G_c`` area consumed)."""
        c = self._unit_direction(torch.as_tensor(direction))
        cn = torch.clamp(c[..., 0], min=0.0)
        cs2 = c[..., 1] ** 2 + c[..., 2] ** 2
        work_stiffness = self.kn * cn**2 + self.ks * cs2
        peak_work_traction = work_stiffness * self.onset_amplitude(direction)
        return 2.0 * self.critical_energy(direction) / peak_work_traction

    # -- history -------------------------------------------------------------

    def initial_history(self, shape=(), *, dtype=torch.float64, device=None) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=device)

    # -- core update ---------------------------------------------------------

    def effective_separation(self, separation: torch.Tensor) -> torch.Tensor:
        """``a = sqrt(<d_n>^2 + d_s1^2 + d_s2^2)``."""
        dn = torch.clamp(separation[..., 0], min=0.0)
        ds = separation[..., 1] ** 2 + separation[..., 2] ** 2
        return torch.sqrt(dn**2 + ds)

    def update(self, separation: torch.Tensor, history: torch.Tensor | None = None) -> Cohesive3DResponse:
        """Inelastic update at one (or many) integration points.

        ``separation`` has shape ``(..., 3)``; ``history`` holds the maximum
        effective separation reached so far (same leading shape).
        """
        sep = torch.as_tensor(separation)
        if sep.shape[-1] != 3:
            raise ValueError("separation must have trailing dimension 3 (n, s1, s2)")
        dtype, device = sep.dtype, sep.device
        if history is None:
            hist_old = self.initial_history(sep.shape[:-1], dtype=dtype, device=device)
        else:
            hist_old = torch.as_tensor(history, dtype=dtype, device=device).expand(sep.shape[:-1])

        delta_n = sep[..., 0]
        delta_t = sep[..., 1:]
        dn_pos = torch.clamp(delta_n, min=0.0)
        dn_neg = torch.clamp(delta_n, max=0.0)
        a = self.effective_separation(sep)
        tiny = torch.finfo(dtype).tiny
        a_safe = torch.clamp(a, min=tiny)

        # Work-conjugate direction in the (n, s1, s2) frame.  A zero separation
        # (undamaged, unloaded point) has no direction; substitute an arbitrary
        # unit vector -- every quantity below vanishes by delta_eff == 0.
        null_sep = a <= 0
        cx = torch.where(null_sep, torch.ones_like(a), dn_pos / a_safe)
        cy = torch.where(null_sep, torch.zeros_like(a), delta_t[..., 0] / a_safe)
        cz = torch.where(null_sep, torch.zeros_like(a), delta_t[..., 1] / a_safe)
        cs2 = cy**2 + cz**2
        c = torch.stack((cx, cy, cz), dim=-1)
        work_stiffness = self.kn * cx**2 + self.ks * cs2
        gc = self.critical_energy(c)
        onset = self.onset_amplitude(c)
        failure = 2.0 * gc / torch.clamp(work_stiffness * onset, min=tiny)
        if bool(torch.any(failure <= onset)):
            raise ValueError("fracture energy is too small for the requested mixed-mode direction")

        hist_new = torch.maximum(hist_old, a)
        # Monotonic envelope value at a given amplitude.
        def envelope(x: torch.Tensor) -> torch.Tensor:
            elastic = x
            softening = onset * (failure - x) / (failure - onset)
            return torch.where(x <= onset, elastic, torch.where(x < failure, softening, torch.zeros_like(x)))

        g_mono = envelope(torch.clamp(a, min=0.0))
        h_load = torch.where(
            a <= onset,
            torch.ones_like(a),
            torch.where(a < failure, g_mono / torch.clamp(a, min=tiny), torch.zeros_like(a)),
        )
        # d h / d a on the loading branch:  h = a0 (a_f - a) / (a (a_f - a0))
        #                                 -> h' = -a0 a_f / ((a_f - a0) a^2)
        h_prime = torch.where(
            (a > onset) & (a < failure),
            -(onset / (failure - onset)) * failure / a_safe**2,
            torch.zeros_like(a),
        )
        g_hist = envelope(hist_new)
        h_secant = g_hist / torch.clamp(hist_new, min=tiny)

        loading = a >= hist_old
        h = torch.where(loading, h_load, h_secant)
        hp = torch.where(loading, h_prime, torch.zeros_like(a))

        k = torch.stack(
            (
                torch.full_like(a, self.kn),
                torch.full_like(a, self.ks),
                torch.full_like(a, self.ks),
            ),
            dim=-1,
        )
        delta_eff = torch.stack((dn_pos, delta_t[..., 0], delta_t[..., 1]), dim=-1)
        traction = k * delta_eff * h[..., None]
        traction = traction + torch.stack((self.kn * dn_neg, torch.zeros_like(a), torch.zeros_like(a)), dim=-1)

        # Exact consistent tangent:
        #   dt_i/ddelta_m = J_i k_i h delta_im + k_i delta_eff_i dh/ddelta_m + kn (1-J_0) delta_i0
        # with dh/ddelta_m = h' c_m + S . (dc/ddelta_m), where S collects the
        # sensitivity of the envelope to the mode-mix direction c (the onset
        # amplitude, the failure amplitude and BK energy all depend on c, and
        # c depends on delta, so a Newton tangent that freezes the envelope is
        # *not* the derivative of the discrete law -- these terms are).
        tension = (delta_n > 0).to(dtype)
        jac_clamp = torch.stack((tension, torch.ones_like(tension), torch.ones_like(tension)), dim=-1)
        tangent = torch.diag_embed(k * h[..., None] * jac_clamp)
        coef = (k * delta_eff) * hp[..., None]
        tangent = tangent + coef[..., :, None] * c[..., None, :]

        # -- envelope sensitivity at the historical softening amplitude --------
        # Fixed-history unloading still changes the envelope with direction.
        softening = (hist_new > onset) & (hist_new < failure)
        if bool(torch.any(softening)):
            cs = torch.sqrt(torch.clamp(cs2, min=0.0))
            dn0 = self.tn0 / self.kn
            ds0 = self.ts0 / self.ks
            sinv = torch.where(cs > 0, 1.0 / torch.clamp(cs, min=tiny), torch.zeros_like(cs))
            # d onset / d c
            dO = torch.stack(
                (
                    -onset**3 * cx / dn0**2,
                    -onset**3 * cy / ds0**2,
                    -onset**3 * cz / ds0**2,
                ),
                dim=-1,
            )
            # BK energy derivative: f = ks cs^2 / kw, Gc = gic + (giic-gic) f^eta
            frac = torch.clamp(self.ks * cs2 / torch.clamp(work_stiffness, min=tiny), min=0.0, max=1.0)
            dfrac = torch.stack(
                (
                    -2.0 * self.kn * cx * frac / torch.clamp(work_stiffness, min=tiny),
                    2.0 * self.ks * cy * (1.0 - frac) / torch.clamp(work_stiffness, min=tiny),
                    2.0 * self.ks * cz * (1.0 - frac) / torch.clamp(work_stiffness, min=tiny),
                ),
                dim=-1,
            )
            # ``frac`` has the history shape ``(...)``, ``dfrac`` the component
            # shape ``(..., 3)``: the mixing weight and the BK denominator must
            # be broadcast along the component axis explicitly (``[..., None]``).
            # Without it the trailing axis silently aligns with the *component*
            # axis whenever three integration points happen to be in the batch
            # (each point's weight then multiplies its neighbour's derivative)
            # and raises a shape error for every other batch size, which is why
            # the batched softening path is pinned by tests/test_cohesive3d.py.
            mixing = torch.clamp(frac, min=tiny) ** (self.eta - 1.0)
            dgc = (self.giic - self.gic) * self.eta * mixing[..., None] * dfrac
            dkw = torch.stack(
                (2.0 * self.kn * cx, 2.0 * self.ks * cy, 2.0 * self.ks * cz), dim=-1
            )
            dF = (
                2.0 * dgc / torch.clamp(work_stiffness * onset, min=tiny)[..., None]
                - failure[..., None] * dkw / torch.clamp(work_stiffness, min=tiny)[..., None]
                - (failure / onset)[..., None] * dO
            )
            h_O = h / onset + h / (failure - onset)
            b_safe = torch.where(softening, hist_new, torch.ones_like(hist_new))
            h_F = onset * (hist_new - onset) / (b_safe * (failure - onset) ** 2)
            # S = h_O dO/dc + h_F dF/dc (historical softening, including unloading)
            sens = h_O[..., None] * dO + h_F[..., None] * dF
            sens = torch.where(softening[..., None], sens, torch.zeros_like(sens))
            diag_j = torch.diag_embed(jac_clamp)
            dc_ddelta = (diag_j - c[..., :, None] * c[..., None, :]) / a_safe[..., None, None]
            # (dc/ddelta)_mi S_i  -> contract over the c index
            dh_extra = torch.einsum("...mi,...i->...m", dc_ddelta, sens)
            tangent = tangent + (k * delta_eff)[..., :, None] * dh_extra[..., None, :]
        compression = torch.diag_embed(
            torch.stack(
                (
                    self.kn * (1.0 - tension),
                    torch.zeros_like(tension),
                    torch.zeros_like(tension),
                ),
                dim=-1,
            )
        )
        tangent = tangent + compression
        damage = torch.clamp(1.0 - h, min=0.0, max=1.0)
        dissipated = self._dissipated_work(hist_new, work_stiffness, onset, failure)
        return Cohesive3DResponse(traction, tangent, damage, hist_new, dissipated)

    # -- energy accounting ---------------------------------------------------

    def _dissipated_work(
        self,
        history: torch.Tensor,
        work_stiffness: torch.Tensor,
        onset: torch.Tensor,
        failure: torch.Tensor,
    ) -> torch.Tensor:
        """Closed-form dissipated work per unit area at effective opening ``history``.

        With the bilinear envelope in the work-conjugate direction,

        ``W_tot(x) = int_0^x t_eff(s) ds``  and  ``W_el(x) = t_eff(x) x / 2``

        (the secant unloading branch stores exactly ``W_el``), the dissipated
        work is ``W_tot(x) - W_el(x)``.  It vanishes on the elastic branch,
        equals ``G_c`` at ``x = a_f`` and is constant beyond failure.  The
        algebra is done on the *clamped* history so it stays finite and
        monotone for any input.
        """
        tiny = torch.finfo(history.dtype).tiny
        span = torch.clamp(failure - onset, min=tiny)
        x = torch.clamp(history, min=0.0)
        x_c = torch.minimum(x, failure)  # past failure the envelope is exhausted
        elastic_part = 0.5 * work_stiffness * torch.clamp(x_c, max=onset) ** 2
        softened = torch.clamp(x_c - onset, min=0.0)
        softening_part = (
            work_stiffness
            * onset
            / span
            * (failure * softened - 0.5 * torch.clamp(x_c**2 - onset**2, min=0.0))
        )
        total_work = elastic_part + softening_part
        envelope_traction = torch.where(
            x_c <= onset,
            work_stiffness * x_c,
            work_stiffness * onset * torch.clamp(failure - x_c, min=0.0) / span,
        )
        stored = torch.where(
            x_c <= onset, 0.5 * work_stiffness * x_c**2, 0.5 * envelope_traction * x_c
        )
        return torch.clamp(total_work - stored, min=0.0)

    def dissipated_energy(
        self, separation: torch.Tensor, history: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Dissipated energy per unit reference area [J/m^2] at ``separation``.

        This is the state function ``W_d(h)`` where ``h = max(history, a)`` is
        the maximum effective opening, evaluated with the BK parameters of the
        *current* work-conjugate direction -- exactly the envelope that the
        traction :meth:`update` returns.  Consequences:

        * elastic loading/unloading (``h <= onset``) dissipates nothing;
        * a monotonic (fixed-direction) path up to failure dissipates
          ``G_c(direction)`` -- the closed form matches a path integral of
          ``t . d(delta)`` to the quadrature error of the integral;
        * because the state function uses the current direction, a path that
          *rotates* the mode mix does not integrate exactly; the residual is
          measured in ``benchmarks/cohesive3d_verification_tables.py``.

        Useful for energy balances of a nonlinear solution (the dissipated
        energy of an interface patch is ``sum_gp A_gp W_d``), for R-curve /
        damage post-processing, and as an independent oracle for the traction
        law (its derivative along a proportional path is the traction).
        """
        sep = torch.as_tensor(separation)
        if sep.shape[-1] != 3:
            raise ValueError("separation must have trailing dimension 3 (n, s1, s2)")
        dtype = sep.dtype
        if history is None:
            hist_old = self.initial_history(sep.shape[:-1], dtype=dtype, device=sep.device)
        else:
            hist_old = torch.as_tensor(history, dtype=dtype, device=sep.device).expand(sep.shape[:-1])
        a = self.effective_separation(sep)
        tiny = torch.finfo(dtype).tiny
        a_safe = torch.clamp(a, min=tiny)
        null_sep = a <= 0
        cx = torch.where(null_sep, torch.ones_like(a), torch.clamp(sep[..., 0], min=0.0) / a_safe)
        cy = torch.where(null_sep, torch.zeros_like(a), sep[..., 1] / a_safe)
        cz = torch.where(null_sep, torch.zeros_like(a), sep[..., 2] / a_safe)
        cs2 = cy**2 + cz**2
        c = torch.stack((cx, cy, cz), dim=-1)
        work_stiffness = self.kn * cx**2 + self.ks * cs2
        onset = self.onset_amplitude(c)
        failure = 2.0 * self.critical_energy(c) / torch.clamp(work_stiffness * onset, min=tiny)
        hist_new = torch.maximum(hist_old, a)
        return self._dissipated_work(hist_new, work_stiffness, onset, failure)

    def envelope_traction(self, separation: torch.Tensor) -> torch.Tensor:
        """Monotonic (virgin loading) traction for curve oracles -- no history."""
        sep = torch.as_tensor(separation)
        if sep.shape[-1] != 3:
            raise ValueError("separation must have trailing dimension 3 (n, s1, s2)")
        a = self.effective_separation(sep)
        tiny = torch.finfo(sep.dtype).tiny
        a_safe = torch.clamp(a, min=tiny)
        delta_eff = torch.stack(
            (torch.clamp(sep[..., 0], min=0.0), sep[..., 1], sep[..., 2]), dim=-1
        )
        null_sep = a <= 0
        c = torch.where(
            null_sep[..., None],
            torch.zeros_like(delta_eff) + torch.tensor([1.0, 0.0, 0.0], dtype=sep.dtype, device=sep.device),
            delta_eff / a_safe[..., None],
        )
        onset = self.onset_amplitude(c)
        failure = self.failure_amplitude(c)
        elastic = a
        softening = onset * (failure - a) / (failure - onset)
        g = torch.where(a <= onset, elastic, torch.where(a < failure, softening, torch.zeros_like(a)))
        h = g / a_safe
        k = torch.stack(
            (torch.full_like(a, self.kn), torch.full_like(a, self.ks), torch.full_like(a, self.ks)), dim=-1
        )
        return k * delta_eff * h[..., None]


# --------------------------------------------------------------------------- #
# Element formulation: 8-node zero-thickness cohesive element (COH3D8 topology)
# --------------------------------------------------------------------------- #

_GAUSS_2X2 = (
    (-1.0 / 3.0**0.5, -1.0 / 3.0**0.5),
    (1.0 / 3.0**0.5, -1.0 / 3.0**0.5),
    (1.0 / 3.0**0.5, 1.0 / 3.0**0.5),
    (-1.0 / 3.0**0.5, 1.0 / 3.0**0.5),
)


def cohesive_hex8_quadrature(*, dtype=torch.float64, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    """2x2 Gauss points and weights on the mid-surface ``[-1,1]^2``."""
    points = torch.tensor(_GAUSS_2X2, dtype=dtype, device=device)
    weights = torch.ones(4, dtype=dtype, device=device)
    return points, weights


def cohesive_shape_functions(xi: float, eta: float, *, dtype=torch.float64, device=None):
    """Bilinear shape functions and their natural-coordinate derivatives.

    Node order (COH3D8): 0=(−1,−1), 1=(+1,−1), 2=(+1,+1), 3=(−1,+1).
    """
    xi_i = torch.tensor([-1.0, 1.0, 1.0, -1.0], dtype=dtype, device=device)
    eta_i = torch.tensor([-1.0, -1.0, 1.0, 1.0], dtype=dtype, device=device)
    n = 0.25 * (1.0 + xi * xi_i) * (1.0 + eta * eta_i)
    dn_dxi = 0.25 * xi_i * (1.0 + eta * eta_i)
    dn_deta = 0.25 * eta_i * (1.0 + xi * xi_i)
    return n, dn_dxi, dn_deta


def mid_surface_frame(coordinates: torch.Tensor, *, dtype=None, device=None):
    """Mid-surface frame at a Gauss point.

    Parameters
    ----------
    coordinates : ``(8, 3)`` element node coordinates, nodes 0--3 on face −,
                 nodes 4--7 on face +.
    Returns
    -------
    normal, e1, e2 : orthonormal interface triad (rows of the rotation ``Q``).
    jacobian : ``|t_xi x t_eta|`` at the Gauss point (area density).
    n : shape functions at the Gauss point.
    mid : mid-surface coordinates of the four corners.
    """
    dtype = dtype or coordinates.dtype
    device = device or coordinates.device
    coords = torch.as_tensor(coordinates, dtype=dtype, device=device)
    if coords.shape != (8, 3):
        raise ValueError("cohesive_hex8_response expects 8 node coordinates of shape (8,3)")
    bottom, top = coords[0:4], coords[4:8]
    mid = 0.5 * (bottom + top)
    points, weights = cohesive_hex8_quadrature(dtype=dtype, device=device)
    frames = []
    for gp in range(points.shape[0]):
        xi, eta = float(points[gp, 0]), float(points[gp, 1])
        n, dn_dxi, dn_deta = cohesive_shape_functions(xi, eta, dtype=dtype, device=device)
        t_xi = dn_dxi @ mid
        t_eta = dn_deta @ mid
        cross = torch.linalg.cross(t_xi, t_eta)
        jac = torch.linalg.vector_norm(cross)
        if float(jac) <= torch.finfo(dtype).eps:
            raise ValueError("degenerate cohesive element: zero mid-surface area")
        normal = cross / jac
        e1 = t_xi / torch.linalg.vector_norm(t_xi)
        e2 = torch.linalg.cross(normal, e1)
        e2 = e2 / torch.linalg.vector_norm(e2)
        frames.append((normal, e1, e2, jac, n))
    return frames, weights, mid


def interface_area(coordinates: torch.Tensor, *, dtype=None, device=None) -> torch.Tensor:
    """Total mid-surface area of one cohesive element."""
    frames, weights, _ = mid_surface_frame(coordinates, dtype=dtype, device=device)
    area = torch.zeros((), dtype=weights.dtype, device=weights.device)
    for (_, _, _, jac, _), w in zip(frames, weights):
        area = area + w * jac
    return area



# --------------------------------------------------------------------------- #
# Kinematics: separation measures for the two formulations
# --------------------------------------------------------------------------- #


def _check_kinematics(kinematics: str) -> str:
    if kinematics not in ("small_strain", "corotational"):
        raise ValueError("kinematics must be 'small_strain' or 'corotational'")
    return kinematics


def _small_strain_separations(coordinates: torch.Tensor, displacements: torch.Tensor) -> torch.Tensor:
    """``delta = R_ref (u_top - u_bottom)`` at each Gauss point, shape ``(4, 3)``.

    This is the separation measure of the original (``small_strain``)
    formulation: the local frame is the *reference* frame, so only the relative
    displacement vector enters.
    """
    frames, _, _ = mid_surface_frame(coordinates, dtype=coordinates.dtype, device=coordinates.device)
    jump = displacements[4:8] - displacements[0:4]
    out = []
    for normal, e1, e2, _, n in frames:
        rotation = torch.stack((normal, e1, e2))
        out.append(torch.einsum("a,ab->b", n, jump @ rotation.T))
    return torch.stack(out)


def _corotational_separations(coordinates: torch.Tensor, displacements: torch.Tensor) -> torch.Tensor:
    """Corotational separation, shape ``(4, 3)``, differentiable in ``displacements``.

    ``delta = sum_a N_a [ R_cur (x_a^top - x_a^bot) - R_ref (X_a^top - X_a^bot) ]``

    with ``R_cur`` the local frame of the **current** mid-surface and ``R_ref``
    the local frame of the reference mid-surface (rows ``(n, s1, s2)``).  For a
    rigid rotation ``x_top - x_bot = R (X_top - X_bot)`` and ``R_cur = R_ref R^T``,
    so both terms coincide and the separation vanishes identically -- at any
    rotation angle.  A pure rigid translation changes neither term.
    """
    dtype = coordinates.dtype
    device = coordinates.device
    current = coordinates + displacements
    frames_cur, _, _ = mid_surface_frame(current, dtype=dtype, device=device)
    frames_ref, _, _ = mid_surface_frame(coordinates, dtype=dtype, device=device)
    gap_cur = current[4:8] - current[0:4]
    gap_ref = coordinates[4:8] - coordinates[0:4]
    out = []
    for (n_cur, e1_cur, e2_cur, _, n), (n_ref, e1_ref, e2_ref, _, _) in zip(frames_cur, frames_ref):
        r_cur = torch.stack((n_cur, e1_cur, e2_cur))
        r_ref = torch.stack((n_ref, e1_ref, e2_ref))
        local = torch.stack([r_cur @ gap_cur[a] - r_ref @ gap_ref[a] for a in range(4)])
        out.append(torch.einsum("a,ab->b", n, local))
    return torch.stack(out)


def cohesive_separations(
    coordinates: torch.Tensor,
    displacements: torch.Tensor,
    *,
    kinematics: str = "small_strain",
) -> torch.Tensor:
    """Per-Gauss-point local separation ``(4, 3)`` for either kinematics."""
    if _check_kinematics(kinematics) == "corotational":
        return _corotational_separations(coordinates, displacements)
    return _small_strain_separations(coordinates, displacements)


def _corotational_response(
    coordinates: torch.Tensor,
    displacements: torch.Tensor,
    law: BKCohesive3DLaw,
    history: torch.Tensor | None,
):
    """Corotational internal force and its exact consistent tangent.

    The tangent splits into a material part and a geometric part that are both
    *exact* for this discrete force, without nested differentiation:

    ``f = sum_gp A_gp B_gp^T t_gp`` with ``B = d(delta)/du``, so

    ``K = sum_gp A_gp B^T D B  +  d/du ( sum_gp A_gp B^T t ) |_{t const}``
    ``  = sum_gp A_gp B^T D B  +  Hess_u ( sum_gp A_gp delta_gp . t_gp )``

    because ``sum_gp A_gp B^T t`` is the gradient of the scalar
    ``sum_gp A_gp delta_gp . t_gp`` for frozen ``t``.  The Hessian carries every
    geometric term, i.e. the sensitivity of the local frame to the nodal
    displacements, which is exactly what a frame-frozen tangent misses.
    """
    dtype = coordinates.dtype
    device = coordinates.device
    frames_ref, weights, _ = mid_surface_frame(coordinates, dtype=dtype, device=device)
    n_gp = len(frames_ref)
    if history is None:
        history = law.initial_history((n_gp,), dtype=dtype, device=device)
    history = torch.as_tensor(history, dtype=dtype, device=device)
    if history.shape != (n_gp,):
        raise ValueError("history must have one entry per Gauss point")
    # Reference-area quadrature: the interface neither gains nor loses area, so
    # the formulation stays conservative in the reference configuration.
    areas = torch.stack([w * frames_ref[gp][3] for gp, w in enumerate(weights)])

    def separations(flat: torch.Tensor) -> torch.Tensor:
        return _corotational_separations(coordinates, flat.reshape(8, 3))

    flat_u = displacements.reshape(8 * 3)
    delta = separations(flat_u)
    responses = [law.update(delta[gp], history[gp]) for gp in range(n_gp)]
    traction = torch.stack([r.traction for r in responses]).detach()
    material = torch.stack([r.tangent for r in responses]).detach()

    weighted_traction = (areas.unsqueeze(-1) * traction).detach()

    def potential(flat: torch.Tensor) -> torch.Tensor:
        return (separations(flat) * weighted_traction).sum()

    force = torch.autograd.functional.jacobian(potential, flat_u, vectorize=True).reshape(-1)
    geometric = torch.autograd.functional.hessian(potential, flat_u, vectorize=True)
    b_matrix = torch.autograd.functional.jacobian(separations, flat_u, vectorize=True)  # (n_gp,3,24)
    tangent = geometric + torch.einsum("g,gim,gij,gjn->mn", areas, b_matrix, material, b_matrix)

    frames_cur, _, _ = mid_surface_frame(coordinates + displacements, dtype=dtype, device=device)
    diagnostics = {
        "separation": separations(flat_u),
        "traction": traction,
        "area": areas,
        "damage": torch.stack([r.damage.reshape(()) for r in responses]),
        "normal": torch.stack([frames_cur[gp][0] for gp in range(n_gp)]),
        "normal_reference": torch.stack([frames_ref[gp][0] for gp in range(n_gp)]),
        "dissipated_per_area": torch.stack([r.dissipated_energy.reshape(()) for r in responses]),
        "dissipated_energy": torch.stack(
            [areas[gp] * r.dissipated_energy.reshape(()) for gp, r in enumerate(responses)]
        ).sum(),
        "kinematics": "corotational",
    }
    histories = torch.stack([r.history.reshape(()) for r in responses])
    return force.reshape(8, 3), tangent, histories, diagnostics


def cohesive_hex8_response(
    coordinates: torch.Tensor,
    displacements: torch.Tensor,
    law: BKCohesive3DLaw,
    history: torch.Tensor | None = None,
    *,
    kinematics: str = "small_strain",
):
    """Internal force and consistent tangent of one 8-node cohesive element.

    Parameters
    ----------
    coordinates : ``(8, 3)`` reference node coordinates.
    displacements : ``(8, 3)`` nodal displacements.
    law : :class:`BKCohesive3DLaw`.
    history : optional ``(4,)`` per-Gauss-point maximum effective separation.
    kinematics : ``"small_strain"`` (default, reference-frame separation,
        infinitesimal interface rotation only) or ``"corotational"`` (current
        mid-surface frame, objective under arbitrary rigid rotation; see the
        module docstring).

    Returns
    -------
    force : ``(8, 3)`` nodal internal forces.
    tangent : ``(24, 24)`` consistent tangent (ordering ``node*3 + comp``).
    history : ``(4,)`` updated history.
    diagnostics : dict with per-Gauss-point ``separation`` (3,), ``traction``
        (3,), ``area`` (scalar), ``damage`` (scalar), ``normal`` (3,), plus the
        energy accounting ``dissipated_per_area`` (4,) in J/m^2 and the element
        total ``dissipated_energy`` (scalar) in J, summed over the Gauss points
        with their reference areas.
    """
    if _check_kinematics(kinematics) == "corotational":
        return _corotational_response(coordinates, displacements, law, history)
    dtype = coordinates.dtype
    device = coordinates.device
    frames, weights, _ = mid_surface_frame(coordinates, dtype=dtype, device=device)
    if history is None:
        history = law.initial_history((len(frames),), dtype=dtype, device=device)
    history = torch.as_tensor(history, dtype=dtype, device=device)
    if history.shape != (len(frames),):
        raise ValueError("history must have one entry per Gauss point")

    force = torch.zeros((8, 3), dtype=dtype, device=device)
    tangent = torch.zeros((24, 24), dtype=dtype, device=device)
    separations = []
    tractions = []
    areas = []
    damages = []
    new_history = []
    normals = []
    dissipated = []
    dissipated_areas = []

    for gp, ((normal, e1, e2, jac, n), w) in enumerate(zip(frames, weights)):
        # Rows of the rotation are the local (n, s1, s2) axes; (n, e1, e2) is a
        # cyclic permutation of the right-handed triad (e1, e2, n), hence det=+1.
        rotation = torch.stack((normal, e1, e2))  # local = rotation @ global
        jump = displacements[4:8] - displacements[0:4]  # (4,3)
        # local separation at this Gauss point
        local_jump = jump @ rotation.T  # (4,3)
        separation = torch.einsum("a,ab->b", n, local_jump)
        response = law.update(separation, history[gp])
        area = w * jac
        # B matrix: 3 x 24
        b = torch.zeros((3, 24), dtype=dtype, device=device)
        for a in range(4):
            block = n[a] * rotation  # 3x3
            b[:, 3 * a : 3 * a + 3] = -block
            b[:, 3 * (a + 4) : 3 * (a + 4) + 3] = block
        force = force + (b.T @ response.traction).reshape(8, 3) * area
        tangent = tangent + area * (b.T @ response.tangent @ b)
        separations.append(separation)
        tractions.append(response.traction)
        areas.append(area)
        damages.append(response.damage)
        normals.append(normal)
        new_history.append(response.history)
        dissipated.append(area * response.dissipated_energy.reshape(()))
        dissipated_areas.append(response.dissipated_energy)

    diagnostics = {
        "separation": torch.stack(separations),
        "traction": torch.stack(tractions),
        "area": torch.stack(areas),
        "damage": torch.stack([d.reshape(()) for d in damages]),
        "normal": torch.stack(normals),
        "dissipated_per_area": torch.stack([d.reshape(()) for d in dissipated_areas]),
        "dissipated_energy": torch.stack([d.reshape(()) for d in dissipated]).sum(),
        "kinematics": "small_strain",
    }
    return force, tangent, torch.stack([h.reshape(()) for h in new_history]), diagnostics


def assemble_cohesive_interface(
    coordinates: torch.Tensor,
    connectivity: torch.Tensor,
    displacements: torch.Tensor,
    law: BKCohesive3DLaw,
    histories: torch.Tensor | None = None,
    *,
    n_dofs: int | None = None,
    kinematics: str = "small_strain",
):
    """Dense assembly of a pre-meshed interface patch.

    Parameters
    ----------
    coordinates : ``(n_node, 3)`` global node coordinates.
    connectivity : ``(n_elem, 8)`` cohesive element node indices (global).
    displacements : ``(n_node, 3)`` or ``(n_dofs,)`` global displacement vector.
    histories : optional ``(n_elem, 4)``.
    """
    dtype = coordinates.dtype
    device = coordinates.device
    n_node = coordinates.shape[0]
    if displacements.ndim == 1:
        if displacements.numel() != 3 * n_node:
            raise ValueError("displacement vector size must be 3 * n_node")
        u = displacements.reshape(n_node, 3)
    else:
        u = displacements
    n_dofs = n_dofs or 3 * n_node
    force = torch.zeros(n_dofs, dtype=dtype, device=device)
    tangent = torch.zeros((n_dofs, n_dofs), dtype=dtype, device=device)
    new_histories = []
    for e, conn in enumerate(connectivity):
        conn = conn.to(torch.long)
        coords = coordinates[conn]
        elem_u = u[conn]
        hist = None if histories is None else histories[e]
        f, k, hist_new, _ = cohesive_hex8_response(
            coords, elem_u, law, hist, kinematics=kinematics
        )
        dofs = (3 * conn[:, None] + torch.arange(3, device=device)[None, :]).reshape(-1)
        force = force.index_add(0, dofs, f.reshape(-1))
        tangent = tangent.index_put(
            (dofs[:, None].expand(-1, dofs.numel()), dofs[None, :].expand(dofs.numel(), -1)),
            k,
            accumulate=True,
        )
        new_histories.append(hist_new)
    histories_out = torch.stack(new_histories) if new_histories else None
    return force, tangent, histories_out