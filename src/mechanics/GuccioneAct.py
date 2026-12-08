# Guccione2 et al. 1993: Simple time varying elastance type active contraction model
# This modification account for nonuniform spatial activation
# to is a function of space, FE model using gauss points

import dolfin as df
import math
import numpy as np


class GuccioneAct(object):
    def __init__(self, params):
        self.parameters = self.default_parameters()
        self.parameters.update(params)

        deg = self.parameters["deg"]
        bivMesh = self.parameters["mesh"]
        mesh = bivMesh

        comm = df.MPI.comm_world
        if df.MPI.rank(comm) == 0:
            print("Using Guccione Active model")

        self.t_init = self.parameters["t_init"]
        self.isActive = self.parameters["isActive"]

        if df.MPI.rank(comm) == 0:
            print("t_init vector is :")
            print(self.t_init.vector().array())

            print("isActive vector is :")
            print(self.isActive.vector().array())

        isActive_write_elem = df.FunctionSpace(mesh, "CG", 1)
        self.isActive_write_elem = isActive_write_elem

        t_init_write_elem = df.FunctionSpace(mesh, "CG", 1)
        self.t_init_write_elem = t_init_write_elem

    def default_parameters(self):
        return {
            "material params": {
                "tau": 30,
                "t_trans": 320,
                "B": 4.75,
                "t0": 275,
                "deg": 4,
                "l0": 1.58,
                "Tmax": 135.7e3,
                "Ca0": 4.35,
                "Ca0max": 4.35,
                "m": 1048,
                "b": -1675,
            }
        }

    def get_material_params(self):
        return self.parameters["material params"]

    def pk2_stress(self):
        Ca0 = self.parameters["material params"]["Ca0"]
        Tmax = self.parameters["material params"]["Tmax"]

        Ct = self.activation_modulation()
        ECa = self.calcium_equivalent()

        Sact = (Tmax * Ct * Ca0**2.0) / (Ca0**2.0 + ECa**2.0)

        return Sact

    #    Jay's original
    def calcium_equivalent(self):
        Ca0max = self.parameters["material params"]["Ca0max"]
        B = self.parameters["material params"]["B"]

        stretch_over_l0 = self.fiber_stretch_excess()
        denom = df.sqrt(df.exp(B * (stretch_over_l0)) - 1)

        ECa = Ca0max / denom

        return ECa

    def fiber_stretch_excess(self):
        _, ls = self._fiber_stretch_and_scaled()
        mp = self.parameters["material params"]
        l0 = mp["l0"]
        buffer = mp.get("l_range_buffer", 0.002)
        # Smooth (C-inf) slack floor — see BurkhoffTimevarying3.fiber_stretch_excess.
        # Softplus smooth-max replaces the hard max(ls-l0, buffer) kink so the
        # active-stress field is continuous and marginally-short fibres decline
        # smoothly instead of collapsing to a near-zero plateau (the dead-zone).
        k = mp.get("l_softplus_k", 150.0)
        z = k * (ls - l0 - buffer)
        softplus = df.conditional(df.gt(z, 0.0), z, 0.0) + df.ln(1.0 + df.exp(-abs(z)))
        ls_l0 = buffer + softplus / k

        return ls_l0

    def relaxation_time(self):
        b = self.parameters["material params"]["b"]
        m = self.parameters["material params"]["m"]
        _, ls = self._fiber_stretch_and_scaled()

        tr = m * ls + b

        return tr

    def activation_modulation(self):
        w1, w2 = self._compute_w1_w2()
        return 0.5 * (1 - df.cos(w1 + w2))

    def _activation_windows(self):
        t0 = self.parameters["material params"]["t0"]
        t_a = self.parameters["t_a"]  # current time

        t_init = self.t_init
        t_since_activation = t_a - t_init
        tr = self.relaxation_time()

        active = df.conditional(gt(t_since_activation, df.Constant(0.0)), 1.0, 0.0)
        sentinel = df.conditional(lt(t_since_activation, df.Constant(9998.0)), 1.0, 0.0)
        within_rise = df.conditional(lt(t_since_activation, t0), 1.0, 0.0)
        decay_window = df.conditional(lt(t_since_activation, t0 + tr), 1.0, 0.0)
        post_rise = df.conditional(le(t0, t_since_activation), 1.0, 0.0)

        return (
            t_since_activation,
            t0,
            tr,
            active,
            sentinel,
            within_rise,
            decay_window,
            post_rise,
        )

    def _compute_w1_w2(self):
        (
            t_since_activation,
            t0,
            tr,
            active,
            sentinel,
            within_rise,
            decay_window,
            post_rise,
        ) = self._activation_windows()

        w1 = sentinel * active * within_rise * df.pi * t_since_activation / t0
        w2 = post_rise * decay_window * df.pi * (t_since_activation - t0 + tr) / tr
        return w1, w2

    def activation_rise(self):
        w1, _ = self._compute_w1_w2()
        return w1

    def activation_decay(self):
        _, w2 = self._compute_w1_w2()
        return w2

    def _fiber_stretch_and_scaled(self):
        F = self.parameters["Fmat"]
        f0 = self.parameters["fiber"]
        Cmat = F.T * F
        lmbda = df.sqrt(df.dot(f0, Cmat * f0))
        ls = lmbda * 1.85
        return lmbda, ls

    def fiber_stretch(self):
        lmbda, _ = self._fiber_stretch_and_scaled()

        return lmbda

    # Backward-compatible aliases
    def ECa(self):
        return self.calcium_equivalent()

    def ls_l0(self):
        return self.fiber_stretch_excess()

    def tr(self):
        return self.relaxation_time()

    def Ct(self):
        return self.activation_modulation()

    def w1(self):
        return self.activation_rise()

    def w2(self):
        return self.activation_decay()

    def lmbda(self):
        return self.fiber_stretch()
