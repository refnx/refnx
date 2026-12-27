# Copyright (c) 2011-2026 A. R. J. Nelson, Australian Nuclear Science and Technology Organisation
# SPDX-License-Identifier: BSD-3-Clause

import pickle
import sys
import time
from importlib import resources
from pathlib import Path

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_almost_equal, assert_equal
from scipy import stats

# Before removing what appear to be unused imports think twice.
# Some of the tests use eval, which requires the imports.
import refnx
import refnx.reflect.tests
from refnx._lib import MapWrapper
from refnx.analysis import (
    CurveFitter,
    Interval,
    Objective,
    Parameter,
    Parameters,
    Transform,
)
from refnx.dataset import ReflectDataset
from refnx.reflect import (
    SLD,
    Footprint,
    FresnelTransform,
    MagneticSlab,
    MaterialSLD,
    MixedReflectModel,
    PolarisedReflectModel,
    ReflectModel,
    ReflectModelTL,
    Slab,
    SpinChannel,
    Structure,
    _reflect,
    choose_dq_type,
    reflect_model,
    reflectivity,
    use_reflect_backend,
)
from refnx.reflect._creflect import gepore
from refnx.util import general

BACKENDS = list(reflect_model.available_backends())

# TODO re-enable pyopencl tests at some point
# pyopencl making issues on GHActions on macOS as of 11 May 2021
if sys.platform == "darwin":
    try:
        BACKENDS.remove("pyopencl")
    except ValueError:
        pass


class TestReflect:
    def setup_method(self):
        self.pth = resources.files(refnx.reflect.tests)

        sio2 = SLD(3.47, name="SiO2")
        air = SLD(0, name="air")
        si = SLD(2.07, name="Si")
        d2o = SLD(6.36, name="D2O")
        polymer = SLD(1, name="polymer")

        self.structure = air | sio2(100, 2) | si(0, 3)

        theoretical = np.loadtxt(self.pth / "theoretical.txt")
        qvals, rvals = np.hsplit(theoretical, 2)
        self.qvals = qvals.flatten()
        self.rvals = rvals.flatten()

        # e361 is an older dataset, but well characterised
        self.structure361 = si | sio2(10, 4) | polymer(200, 3) | d2o(0, 3)
        self.model361 = ReflectModel(self.structure361, bkg=2e-5)

        self.model361.scale.vary = True
        self.model361.bkg.vary = True
        self.model361.scale.range(0.1, 2)
        self.model361.bkg.range(0, 5e-5)

        # d2o
        self.structure361[-1].sld.real.vary = True
        self.structure361[-1].sld.real.range(6, 6.36)

        self.structure361[1].thick.vary = True
        self.structure361[1].thick.range(5, 20)

        self.structure361[2].thick.vary = True
        self.structure361[2].thick.range(100, 220)

        self.structure361[2].sld.real.vary = True
        self.structure361[2].sld.real.range(0.2, 1.5)

        e361 = ReflectDataset(self.pth / "e361r.txt")
        self.qvals361, self.rvals361, self.evals361 = (
            e361.x,
            e361.y,
            e361.y_err,
        )

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_kernel(self, backend):
        slabs = self.structure.slabs()[..., :4]

        # test reflectivity calculation with values generated from Motofit
        with use_reflect_backend(backend) as kernel:
            calc = kernel(self.qvals, slabs)
        assert_almost_equal(calc, self.rvals)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_noncontig_kernel(self, backend):
        # test for non-contiguous Q values
        tempq = self.qvals[0::5]
        slabs = self.structure.slabs()[..., :4]

        assert tempq.flags["C_CONTIGUOUS"] is False

        with use_reflect_backend(backend) as kernel:
            calc = kernel(tempq, slabs)
            assert_almost_equal(calc, self.rvals[0::5])

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_kernel_multithreaded(self, backend):
        slabs = self.structure.slabs()[..., :4]

        # test reflectivity calculation with values generated from Motofit
        with use_reflect_backend(backend) as kernel:
            calc = kernel(self.qvals, slabs, threads=4)
        assert_almost_equal(calc, self.rvals)

    def test_available_backends(self):
        assert "python" in BACKENDS
        assert "c" in BACKENDS
        assert "py_parratt" in BACKENDS
        assert "c_parratt" in BACKENDS
        from refnx.reflect import _creflect, _reflect

        assert _reflect.__file__ != _creflect.__file__

        if "cython" in BACKENDS:
            from refnx.reflect import _cyreflect

            assert "cython_parratt" in BACKENDS
            assert _creflect.__file__ != _cyreflect.__file__

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_first_principles(self, backend):
        # Test a first principles reflectivity calculation, rather than
        # relying on a previous calculation from Motofit code.
        # Here we only examine Fresnel reflectivity from an infinitely
        # sharp interface, we do not examine a rough surface. This is
        # tested by profile slicing in test_structure.
        def kn(q, sld_layer, sld_fronting):
            # wave vector in a given layer
            kvec = np.zeros_like(q, np.complex128)
            sld = complex(sld_layer - sld_fronting) * 1.0e-6
            kvec[:] = np.sqrt(q[:] ** 2.0 / 4.0 - 4.0 * np.pi * sld)
            return kvec

        q = np.linspace(0.001, 1.0, 1001)

        # Is the fresnel reflectivity correct?
        sld1 = 2.07
        sld2 = 6.36

        # first principles calcn
        kf = kn(q, sld1, sld1)
        kb = kn(q, sld2, sld1)
        reflectance = (kf - kb) / (kf + kb)
        reflectivity = reflectance * np.conj(reflectance)

        # now from refnx code
        struct = SLD(sld1)(0, 0) | SLD(sld2)(0, 0)
        slabs = struct.slabs()[..., :4]
        with use_reflect_backend(backend) as kernel:
            assert_allclose(kernel(q, slabs), reflectivity, rtol=1e-14)

        # reverse the direction
        kf = kn(q, sld2, sld2)
        kb = kn(q, sld1, sld2)
        reflectance = (kf - kb) / (kf + kb)
        reflectivity = np.real(reflectance * np.conj(reflectance))

        # now from refnx code
        struct = SLD(sld2)(0, 0) | SLD(sld1)(0, 0)
        slabs = struct.slabs()[..., :4]
        with use_reflect_backend(backend) as kernel:
            # adjusted rtol to allow leeway for 32 bit FPU
            assert_allclose(kernel(q, slabs), reflectivity, rtol=1e-9)

    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_scale_bkg_kernel(self):
        s = self.structure.slabs()[..., :4]

        calcs = []
        for backend in BACKENDS:
            with use_reflect_backend(backend) as kernel:
                calc = kernel(self.qvals, s, scale=2.0)
                calcs.append(calc)
        for calc in calcs[1:]:
            assert_allclose(calc, calcs[0])

        calcs = []
        for backend in BACKENDS:
            with use_reflect_backend(backend) as kernel:
                calc = kernel(self.qvals, s, scale=0.5, bkg=0.1)
                calcs.append(calc)
        for calc in calcs[1:]:
            assert_allclose(calc, calcs[0])

        calcs = []
        for backend in BACKENDS:
            with use_reflect_backend(backend) as kernel:
                calc = kernel(self.qvals, s, scale=0.5, bkg=0.1, threads=2)
                calcs.append(calc)
        for calc in calcs[1:]:
            assert_allclose(calc, calcs[0])

    """
    @np.testing.decorators.knownfailure
    def test_cabeles_parallelised(self):
        # I suppose this could fail if someone doesn't have a multicore
        # computer
        if not TEST_C_REFLECT:
            return

        coefs = np.array([[0, 0, 0, 0],
                          [300, 3, 1e-3, 3],
                          [10, 3.47, 1e-3, 3],
                          [0, 6.36, 0, 3]])

        x = np.linspace(0.01, 0.2, 1000000)
        pstart = time.time()
        _creflect.abeles(x, coefs, threads=0)
        pfinish = time.time()

        sstart = time.time()
        _creflect.abeles(x, coefs, threads=1)
        sfinish = time.time()
        print(sfinish - sstart, pfinish - pstart)
        assert_(0.7 * (sfinish - sstart) > (pfinish - pstart))
    """

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_compare_kernel0(self, backend):
        # test one layer system against the python implementation
        layer0 = np.array([[0, 2.07, 0.01, 3], [0, 6.36, 0.1, 3]])
        with use_reflect_backend("python") as kernel:
            calc1 = kernel(self.qvals, layer0, scale=0.99, bkg=1e-8)

        with use_reflect_backend(backend) as kernel:
            calc2 = kernel(self.qvals, layer0, scale=0.99, bkg=1e-8)
        assert_almost_equal(calc1, calc2)

        # test a negative background
        with use_reflect_backend("python") as kernel:
            calc1 = kernel(self.qvals, layer0, scale=0.99, bkg=-5e-7)

        with use_reflect_backend(backend) as kernel:
            calc2 = kernel(self.qvals, layer0, scale=0.99, bkg=-5e-7)
        assert_almost_equal(calc1, calc2)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_compare_kernel2(self, backend):
        # test two layer system against the python implementation
        layer2 = np.array(
            [
                [0, 2.07, 0.01, 3],
                [10, 3.47, 0.01, 3],
                [100, 1.0, 0.01, 4],
                [0, 6.36, 0.1, 3],
            ]
        )
        with use_reflect_backend("python") as kernel:
            calc1 = kernel(self.qvals, layer2, scale=0.99, bkg=1e-8)

        with use_reflect_backend(backend) as kernel:
            calc2 = kernel(self.qvals, layer2, scale=0.99, bkg=1e-8)
        assert_almost_equal(calc1, calc2)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_kernel_absorption(self, backend):
        # https://github.com/andyfaff/refl1d_analysis/tree/master/notebooks
        q = np.linspace(0.008, 0.05, 500)
        depth = [0, 850, 0]
        rho = [2.067, 4.3, 6.0]
        irho_zero = [0.0, 0.1, 0.0]
        refnx_sigma = [np.nan, 35, 5.0]

        w_zero = np.c_[depth, rho, irho_zero, refnx_sigma]

        with use_reflect_backend("python") as kernel:
            calc1 = kernel(q, w_zero)

        with use_reflect_backend(backend) as kernel:
            calc2 = kernel(q, w_zero)
        assert_almost_equal(calc1, calc2)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_kernel_absorption2(self, backend):
        # https://github.com/andyfaff/refl1d_analysis/tree/master/notebooks
        # this has an appreciable notch just below the critical edge
        refl1d = np.load(self.pth / "absorption.npy")

        q = np.geomspace(0.005, 0.3, 201)
        depth = [0, 1200, 0]
        rho = [2.07, 4.66, 6.36]
        irho = [0, 0.016, 0]
        refnx_sigma = [np.nan, 10, 3]

        slabs = np.c_[depth, rho, irho, refnx_sigma]

        with use_reflect_backend(backend) as kernel:
            calc = kernel(q, slabs)
        assert_almost_equal(calc, refl1d[1])

    def test_gepore_absorption(self):
        q = np.geomspace(0.005, 0.3, 201)
        depth = [0, 1200, 0]
        rho = [2.07, 4.66, 6.36]
        irho = [0, 0.016, 0]
        refnx_sigma = [np.nan, 10, 3]
        extra = np.zeros(3)

        slabs = np.c_[depth, rho, irho, refnx_sigma]

        with use_reflect_backend("c") as kernel:
            calc = kernel(q, slabs)

        slabs2 = np.c_[depth, rho, irho, refnx_sigma, extra, extra]
        pol = gepore(q, slabs2)
        assert_almost_equal(pol[0], calc)

    def test_gepore_orso(self):
        # runs one of the tests from the orso validation suite.
        # q, r--, r-+, r+-, r++
        data = np.loadtxt(self.pth / "test1.dat")
        w = np.array(
            [
                [0, 0, 0, 0, 0, 90],
                [200, 4, 0, 0, 1, 180],
                [200, 2, 0, 0, 1, 90],
                [0, 4, 0, 0, 0, 90],
            ],
            np.float64,
        )
        q = data[:, 0]
        ref = data[:, 1:].T
        pol = gepore(q, w, Aguide=90)
        assert_allclose(pol, ref)

    def test_abeles_vectorised(self):
        w = np.array(
            [
                [0, 2.07, 0, 0],
                [100, 3.45, 0.1, 3],
                [200, 5.0, 0.01, 1],
                [0, 6.0, 0, 5],
            ]
        )
        N = 1024
        var = w.flatten() * 0.05
        var = var * var
        rng = np.random.default_rng()
        w_noise = rng.multivariate_normal(w.flatten(), np.diag(var), size=(N,))
        w_noise = np.reshape(w_noise, (N,) + w.shape)
        x = np.geomspace(0.005, 0.5, 1001)
        scale = rng.normal(loc=1, scale=0.02, size=N)
        bkg = rng.normal(loc=1e-6, scale=1e-7, size=N)

        y = refnx.reflect._creflect.abeles_vectorised(
            x, w_noise, bkg=bkg, scale=scale
        )
        y_test = np.array(
            [
                refnx.reflect.abeles(x, w_noise[i], scale=scale[i], bkg=bkg[i])
                for i in range(N)
            ]
        )
        assert_allclose(y, y_test)

    @pytest.mark.skipif("torch" not in BACKENDS, reason="torch not available")
    @pytest.mark.filterwarnings(
        # message text differs by Python version: "is not supported in
        # Python 3.14+..." there, "is deprecated..." pre-3.14 -- match both.
        "ignore:`torch.jit.script`.*:DeprecationWarning",
        "ignore:`torch.jit.script`.*:FutureWarning",
    )
    def test_torch(self):
        import torch
        from torch.func import jacfwd

        from refnx.reflect._torch_reflect import abeles_torch

        data = [
            [0.0, 0.0, 0.0, 0.0],
            [1500.0, 5.0, 0.0, 3.0],
            [0.0, 2.07, 0.0, 4.0],
        ]
        layers = torch.tensor(data, dtype=torch.float64)
        q = torch.linspace(0.005, 0.3, 250, dtype=torch.float64)
        qn = q.numpy()

        def f(layers_):
            return abeles_torch(q, layers_)

        # forward pass should agree with the C backend
        with use_reflect_backend("c") as kernel:
            calc = kernel(qn, np.array(data))
        assert_allclose(f(layers).numpy(), calc)

        # full Jacobian dR(q_i)/d layers[j, k], forward-mode since layers
        # has far fewer elements than q has points
        J = jacfwd(f)(layers)
        assert J.shape == (qn.size, layers.shape[0], layers.shape[1])

        # pull out the quartz layer's thickness (layers[1, 0]) and SLD
        # (layers[1, 1]) sensitivities
        d_thick = J[:, 1, 0].numpy()
        d_sld = J[:, 1, 1].numpy()
        assert np.all(np.isfinite(d_thick))
        assert np.all(np.isfinite(d_sld))

        # cross-check against central finite differences computed with the
        # C backend
        eps_thick = 1e-3
        layers_p = np.array(data)
        layers_m = np.array(data)
        layers_p[1, 0] += eps_thick
        layers_m[1, 0] -= eps_thick
        with use_reflect_backend("c") as kernel:
            Rp = kernel(qn, layers_p)
            Rm = kernel(qn, layers_m)
        fd_thick = (Rp - Rm) / (2 * eps_thick)
        assert_allclose(d_thick, fd_thick, rtol=1e-4, atol=1e-7)

        eps_sld = 1e-5
        layers_p = np.array(data)
        layers_m = np.array(data)
        layers_p[1, 1] += eps_sld
        layers_m[1, 1] -= eps_sld
        with use_reflect_backend("c") as kernel:
            Rp = kernel(qn, layers_p)
            Rm = kernel(qn, layers_m)
        fd_sld = (Rp - Rm) / (2 * eps_sld)
        assert_allclose(d_sld, fd_sld, rtol=1e-4, atol=1e-7)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_compare_refl1d(self, backend):
        # refl1d calculated with:
        # from refl1d import abeles
        # x = np.linspace(0.005, 0.5, 1001)
        # z = abeles.refl(x / 2,
        #                 [0, 100, 200, 0],
        #                 [2.07, 3.45, 5., 6.],
        #                 irho=[0.0, 0.1, 0.01, 0],
        #                 sigma=[3, 1, 5, 0])
        # a = z.real ** 2 + z.imag ** 2

        layers = np.array(
            [
                [0, 2.07, 0, 0],
                [100, 3.45, 0.1, 3],
                [200, 5.0, 0.01, 1],
                [0, 6.0, 0, 5],
            ]
        )
        x = np.linspace(0.005, 0.5, 1001)
        refl1d = np.load(self.pth / "refl1d.npy")

        with use_reflect_backend(backend) as kernel:
            calc = kernel(x, layers)
        assert_almost_equal(calc, refl1d)

    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_multilayer(self):
        x = np.geomspace(0.005, 0.5, 101)
        air = np.array([0, 0, 0, 0])
        unit_cell = np.array([[30, -2.0, 0, 3], [70, 8.0, 0, 3]])
        backing = np.array([0, 2.07, 0.0001, 3])

        def get_w(repeats=1):
            if repeats:
                filling = np.vstack([unit_cell] * repeats)
                return np.vstack([air, filling, backing])
            else:
                return np.vstack([air, backing])

        backends = list(BACKENDS)
        backends.remove("python")
        f_python = reflect_model.get_reflect_backend("python")

        for i in range(40):
            w = get_w(i)
            canonical_r = f_python(x, w)

            for backend in backends:
                with use_reflect_backend(backend) as kernel:
                    calc = kernel(x, w)
                try:
                    assert_allclose(
                        calc, canonical_r, atol=5.0e-15, rtol=8.0e-13
                    )
                except AssertionError:
                    print(backend, i)
                    raise

    def test_use_reflectivity_backend(self):
        from refnx.reflect import _creflect, _reflect

        reflect_model.kernel = _reflect.abeles

        with use_reflect_backend("c") as f:
            assert f == _creflect.abeles
            assert reflect_model.kernel == _creflect.abeles
        assert reflect_model.kernel == _reflect.abeles

        # this shouldn't error if pyopencl is not installed
        # it should just fall back to 'c'
        reflect_model.use_reflect_backend("pyopencl")

    def test_reverse(self):
        # check that the structure reversal works.
        sio2 = SLD(3.47, name="SiO2")
        air = SLD(0, name="air")
        si = SLD(2.07, name="Si")
        structure = si | sio2(100, 3) | air(0, 2)
        structure.reverse_structure = True

        assert_equal(structure.slabs(), self.structure.slabs())

        calc = structure.reflectivity(self.qvals)
        assert_almost_equal(calc, self.rvals)

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_kernel_reshape(self, backend):
        # reflectivity should be able to deal with multidimensional input
        s = self.structure.slabs()[..., :4]
        reshaped_q = np.reshape(self.qvals, (2, 250))
        reshaped_r = self.rvals.reshape(2, 250)

        with use_reflect_backend(backend) as kernel:
            calc = kernel(reshaped_q, s)
        assert_equal(calc.shape, reshaped_r.shape)
        assert_almost_equal(calc, reshaped_r, 15)

    def test_reflectivity_model(self):
        # test reflectivity calculation with values generated from Motofit
        rff = ReflectModel(self.structure, dq=0)

        # the default for number of threads should be -1
        assert rff.threads == -1

        model = rff.model(self.qvals)
        assert_allclose(model, self.rvals, atol=2e-7)

        # test with ReflectModelTL, i.e. angle, wavelength
        t = np.array([1.0] * len(self.qvals))
        lam = general.wavelength(self.qvals, t)

        footprint = Footprint(100, 0.05)

        rff2 = ReflectModelTL(self.structure, dq=0.0, footprint=footprint)
        model = rff2.model(np.c_[t, lam])
        assert_allclose(model, self.rvals, atol=2e-7)

        # check resolution smearing of ReflectModelTL
        dq = 0.05 * self.qvals
        rff.dq.value = 5.0
        rff2.dq.value = 5.0
        assert_allclose(
            rff2.model(np.c_[t, lam]),
            rff.model(self.qvals, x_err=dq),
            atol=2e-7,
        )

        si = MaterialSLD("Si", 2.33, probe="x-ray")
        au = MaterialSLD("Au", 19.33, probe="x-ray")
        air = SLD(0.0)
        s = air() | au(200, 4) | si(0, 3)
        rff3_model = ReflectModelTL(s, bkg=0.0, dq=0.0)

        _q = np.geomspace(0.01, 1.0, 500)
        fa = general.angle(_q[:250], 1.0)
        sa = general.angle(_q[250:], 2.0)
        lam = np.ones(shape=(500,), dtype=np.float64)
        lam[250:] = 2.0
        tl = np.c_[np.r_[fa, sa], lam]
        r = rff3_model.model(tl)

        # comparison to normal ReflectModel
        rff3_modelc = ReflectModel(s, bkg=0, dq=0.0)
        s.wavelength = 1.0
        r1 = rff3_modelc.model(_q[:250])
        s.wavelength = 2.0
        r2 = rff3_modelc.model(_q[250:])
        assert_allclose(r, np.r_[r1, r2])

    def test_mixed_reflectivity_model(self):
        # test that mixed area model works ok.

        # should be same as data generated from Motofit
        sio2 = SLD(3.47, name="SiO2")
        air = SLD(0, name="air")
        si = SLD(2.07, name="Si")

        s1 = air | sio2(100, 2) | si(0, 3)
        s2 = air | sio2(100, 2) | si(0, 3)

        mixed_model = MixedReflectModel([s1, s2], [0.4, 0.3], dq=0)
        assert_almost_equal(mixed_model(self.qvals), self.rvals * 0.7)

        # now try out the mixed model compared to sum of individual models
        # with smearing, but no background.
        s1 = air | sio2(100, 2) | si(0, 2)
        s2 = air | sio2(50, 3) | si(0, 1)

        mixed_model = MixedReflectModel([s1, s2], [0.4, 0.3], dq=5, bkg=0)
        indiv1 = ReflectModel(s1, bkg=0)
        indiv2 = ReflectModel(s2, bkg=0)

        assert_almost_equal(
            mixed_model(self.qvals),
            (0.4 * indiv1(self.qvals) + 0.3 * indiv2(self.qvals)),
        )

        # now try out the mixed model compared to sum of individual models
        # with smearing, and background.

        mixed_model.bkg.value = 1e-7
        assert_almost_equal(
            mixed_model(self.qvals),
            (0.4 * indiv1(self.qvals) + 0.3 * indiv2(self.qvals) + 1e-7),
        )

    @pytest.mark.parametrize("backend", BACKENDS)
    @pytest.mark.filterwarnings("ignore:Using the SLOW")
    def test_parallel_calculator(self, backend):
        # test that parallel kernel work with a mapper
        q = np.linspace(0.01, 0.5, 1000).reshape(20, 50)
        p0 = np.array(
            [
                [0, 2.07, 0, 0],
                [100, 3.47, 0, 3],
                [500, -0.5, 1e-3, 3],
                [0, 6.36, 0, 3],
            ]
        )

        if backend in ("pyopencl", "jax"):
            # can't do pyopencl in a multiprocessing.Pool
            pytest.skip()

        with use_reflect_backend(backend) as kernel:
            wf = Wrapper_fn(kernel, p0)
            y = map(wf, q)
            with MapWrapper(2) as f:
                z = f(wf, q)
            assert_allclose(z, np.array(list(y)))

    def test_parallel_objective(self):
        # check that a parallel objective works without issue
        # (it could be possible that parallel evaluation fails at a higher
        #  level in e.g. emcee or in scipy.optimize.differential_evolution)
        model = self.model361
        model.threads = 2

        objective = Objective(
            model,
            (self.qvals361, self.rvals361, self.evals361),
            transform=Transform("logY"),
        )
        p0 = np.array(objective.varying_parameters())
        cov = objective.covar()
        walkers = np.random.multivariate_normal(
            np.atleast_1d(p0), np.atleast_2d(cov), size=(100)
        )
        map_logl = np.array(list(map(objective.logl, walkers)))
        map_chi2 = np.array(list(map(objective.chisqr, walkers)))

        wf = Wrapper_fn2(model.model, p0)
        map_mod = np.array(list(map(wf, walkers)))

        with MapWrapper(2) as g:
            mapw_mod = g(wf, walkers)
            mapw_logl = g(objective.logl, walkers)
            mapw_chi2 = g(objective.chisqr, walkers)
        assert_allclose(mapw_logl, map_logl)
        assert_allclose(mapw_chi2, map_chi2)
        assert_allclose(mapw_mod, map_mod)

    def test_reflectivity_fit(self):
        # a smoke test to make sure the reflectivity fit proceeds
        model = self.model361
        objective = Objective(
            model,
            (self.qvals361, self.rvals361, self.evals361),
            transform=Transform("logY"),
        )
        fitter = CurveFitter(objective)
        with np.errstate(invalid="raise"):
            fitter.fit("differential_evolution")

    def test_model_pickle(self):
        model = self.model361
        model.dq = 5.0
        model.dq_type = "constant"
        pkl = pickle.dumps(model)
        unpkl = pickle.loads(pkl)
        assert isinstance(unpkl, ReflectModel)
        for param in unpkl.parameters.flattened():
            try:
                assert isinstance(param, Parameter)
            except AssertionError:
                raise AssertionError(type(param))
        assert unpkl.dq_type == "constant"

    def test_reflectivity_emcee(self):
        model = self.model361
        model.dq = 5.0
        model.threads = 1
        objective = Objective(
            model,
            (self.qvals361, self.rvals361, self.evals361),
            transform=Transform("logY"),
        )
        fitter = CurveFitter(objective, nwalkers=100)

        assert len(objective.generative().shape) == 1
        assert len(objective.residuals().shape) == 1

        res = fitter.fit("least_squares")
        with MapWrapper(2) as g:
            res_mcmc = fitter.sample(
                steps=5, nthin=10, random_state=1, verbose=False, pool=g
            )

        mcmc_val = [mcmc_result.median for mcmc_result in res_mcmc]
        assert_allclose(mcmc_val, res.x, rtol=0.05)
        # mcmc_stderr = [mcmc_result.stderr for mcmc_result in res_mcmc]
        # assert_allclose(mcmc_stderr[1:], res.stderr[1:], rtol=0.25)

    def test_smearedkernel(self):
        # test smeared reflectivity calculation with values generated from
        # Motofit (quadrature precsion order = 13)
        theoretical = np.loadtxt(self.pth / "smeared_theoretical.txt")
        qvals, rvals, dqvals = np.hsplit(theoretical, 3)
        """
        the order of the quadrature precision used to create these smeared
        values in Motofit was 13.
        Do the same here
        """
        rff = ReflectModel(self.structure, quad_order=13)
        calc = rff.model(qvals.flatten(), x_err=dqvals.flatten())

        assert_almost_equal(rvals.flatten(), calc)

    def test_smearedkernel_reshape(self):
        # test smeared reflectivity calculation with values generated from
        # Motofit (quadrature precsion order = 13)
        theoretical = np.loadtxt(self.pth / "smeared_theoretical.txt")
        qvals, rvals, dqvals = np.hsplit(theoretical, 3)
        """
        the order of the quadrature precision used to create these smeared
        values in Motofit was 13.
        Do the same here
        """
        reshaped_q = np.reshape(qvals, (2, 250))
        reshaped_r = np.reshape(rvals, (2, 250))
        reshaped_dq = np.reshape(dqvals, (2, 250))

        rff = ReflectModel(self.structure, quad_order=13)
        calc = rff.model(reshaped_q, x_err=reshaped_dq)

        assert_almost_equal(calc, reshaped_r)

    def test_constant_smearing(self):
        # check that constant dq/q smearing is the same as point by point
        dqvals = 0.05 * self.qvals
        rff = ReflectModel(self.structure, quad_order="ultimate")
        calc = rff.model(self.qvals, x_err=dqvals)

        rff.dq = 5.0
        calc2 = rff.model(self.qvals)

        assert_allclose(calc, calc2, rtol=0.011)

    def test_resolution_kernel(self):
        # check that resolution kernel works, use constant dq/q of 5% as
        # comparison
        slabs = self.structure361.slabs()[:, :4]
        npnts = 1000
        q = np.linspace(0.005, 0.3, npnts)

        # use constant dq/q for comparison
        const_R = reflectivity(
            q,
            slabs,
            scale=1.01,
            bkg=1e-6,
            dq=0.05 * q,
            quad_order=101,
            threads=-1,
        )

        # lets create a kernel.
        kernel = np.zeros((npnts, 2, 501), float)
        sd = 0.05 * q / (2 * np.sqrt(2 * np.log(2)))
        for i in range(npnts):
            kernel[i, 0, :] = np.linspace(
                q[i] - 3.5 * sd[i], q[i] + 3.5 * sd[i], 501
            )
            kernel[i, 1, :] = stats.norm.pdf(
                kernel[i, 0, :], loc=q[i], scale=sd[i]
            )

        kernel_R = reflectivity(q, slabs, scale=1.01, bkg=1e-6, dq=kernel)

        assert_allclose(kernel_R, const_R, rtol=0.002)

        # check that it works with a q_offset
        const_R = reflectivity(
            q,
            slabs,
            scale=1.01,
            bkg=1e-6,
            dq=0.05 * q,
            quad_order=101,
            threads=-1,
            q_offset=0.002,
        )

        kernel_R = reflectivity(
            q, slabs, scale=1.01, bkg=1e-6, dq=kernel, q_offset=0.002
        )
        assert_allclose(kernel_R, const_R, rtol=0.002)

    def test_sld_profile(self):
        # test SLD profile with SLD profile from Motofit.
        np.seterr(invalid="raise")
        profile = np.loadtxt(self.pth / "sld_theoretical_R.txt")
        z, rho = np.split(profile, 2)

        rff = ReflectModel(self.structure)
        z, myrho = rff.structure.sld_profile(z.flatten())
        assert_almost_equal(myrho, rho.flatten())

    def test_modelvals_degenerate_layers(self):
        # try fitting dataset with a deposited layer split into two degenerate
        # layers
        fname = self.pth / "c_PLP0011859_q.txt"
        dataset = ReflectDataset(fname)

        sio2 = SLD(3.47, name="SiO2")
        si = SLD(2.07, name="Si")
        d2o = SLD(6.36, name="D2O")
        polymer = SLD(2.0, name="polymer")

        sio2_l = sio2(30, 3)
        polymer_l = polymer(125, 3)

        structure = si | sio2_l | polymer_l | polymer_l | d2o(0, 3)

        polymer_l.thick.setp(value=125, vary=True, bounds=(0, 250))
        polymer_l.rough.setp(value=4, vary=True, bounds=(0, 8))
        structure[-1].rough.setp(vary=True, bounds=(0, 6))
        sio2_l.rough.setp(value=3.16, vary=True, bounds=(0, 8))

        model = ReflectModel(structure, bkg=2e-6)
        objective = Objective(
            model, dataset, use_weights=False, transform=Transform("logY")
        )

        model.scale.setp(vary=True, bounds=(0, 2))
        model.bkg.setp(vary=True, bounds=(0, 8e-6))

        slabs = structure.slabs()
        assert_equal(slabs[2, 0:2], slabs[3, 0:2])
        assert_equal(slabs[2, 3], slabs[3, 3])
        assert_equal(slabs[1, 3], sio2_l.rough.value)

        f = CurveFitter(objective)
        f.fit(method="differential_evolution", seed=1, maxiter=3, polish=False)

        slabs = structure.slabs()
        assert_equal(slabs[2, 0:2], slabs[3, 0:2])
        assert_equal(slabs[2, 3], slabs[3, 3])

    def test_resolution_speed_comparator(self):
        fname = self.pth / "c_PLP0011859_q.txt"
        dataset = ReflectDataset(fname)

        sio2 = SLD(3.47, name="SiO2")
        si = SLD(2.07, name="Si")
        d2o = SLD(6.36, name="D2O")
        polymer = SLD(2.0, name="polymer")

        sio2_l = sio2(30, 3)
        polymer_l = polymer(125, 3)

        dx = dataset.x_err
        structure = si | sio2_l | polymer_l | polymer_l | d2o(0, 3)
        model = ReflectModel(structure, bkg=2e-6, dq_type="constant")
        objective = Objective(
            model, dataset, use_weights=False, transform=Transform("logY")
        )

        # check that choose_resolution_approach doesn't change state
        # of model
        _ = choose_dq_type(objective)
        assert model.dq_type == "constant"
        assert_equal(dx, objective.data.x_err)

        # # check that the comparison worked
        # const_time = time.time()
        # for i in range(1000):
        #     objective.generative()
        # const_time = time.time() - const_time
        #
        # model.dq_type = "pointwise"
        # point_time = time.time()
        # for i in range(1000):
        #     objective.generative()
        # point_time = time.time() - point_time
        #
        # if fastest_method == "pointwise":
        #     assert point_time < const_time
        # elif fastest_method == "constant":
        #     assert const_time < point_time

        # check that we could use the function to setup a reflectmodel
        ReflectModel(structure, bkg=2e-6, dq_type=choose_dq_type(objective))

    def test_mixed_model(self):
        # test for MixedReflectModel
        air = SLD(0, name="air")
        sio2 = SLD(3.47, name="SiO2")
        si = SLD(2.07, name="Si")

        structure1 = air | sio2(100, 2) | si(0, 3)
        structure2 = air | sio2(50, 3) | si(0, 5)

        # this is out theoretical calculation
        mixed_model_y = 0.4 * structure1.reflectivity(self.qvals)
        mixed_model_y += 0.6 * structure2.reflectivity(self.qvals)

        mixed_model = MixedReflectModel(
            [structure1, structure2], [0.4, 0.6], bkg=0, dq=0
        )

        assert_equal(mixed_model.scales, np.array([0.4, 0.6]))
        assert mixed_model.dq.value == 0

        assert_allclose(mixed_model_y, mixed_model(self.qvals), atol=1e-13)

        # test repr of MixedReflectModel
        q = repr(mixed_model)
        r = eval(q)
        assert_equal(r.scales, np.array([0.4, 0.6]))
        assert r.dq.value == 0

        assert_allclose(mixed_model_y, r(self.qvals), atol=1e-13)

    def test_pnr(self):
        # test pnr calculation
        q = np.linspace(0.01, 0.3, 1001)

        # use for spin channel PNR calculation
        players = np.array(
            [[0, 0, 0, 0, 0], [100, 3, 0, 1, 0], [0, 4, 0, 0, 0]]
        )

        # use for NSF calculation with kernel
        pp_layers = np.array([[0, 0, 0, 0], [100, 4.0, 0, 0], [0, 4, 0, 0]])

        mm_layers = np.array([[0, 0, 0, 0], [100, 2, 0, 0], [0, 4, 0, 0]])

        r = _reflect.pnr(q, players)

        pp = _reflect.abeles(q, pp_layers)
        mm = _reflect.abeles(q, mm_layers)

        assert_allclose(r[0], pp)
        assert_allclose(r[1], mm)

    def test_repr_SpinChannel(self):
        p = SpinChannel.UP_UP
        q = eval(repr(p))
        assert q is SpinChannel.UP_UP

    def test_PolarisedReflectModel(self):
        air = SLD(0.0)
        l1 = MagneticSlab(200, 4, 0, 1, 180)
        l2 = MagneticSlab(200, 2, 0, 1, 90)
        back = MagneticSlab(0, 4, 0, 0, 90)
        s = air | l1 | l2 | back
        _q = np.geomspace(0.01, 0.2, 250)
        q = np.full((1000, 4), np.nan)
        q[:250, 0] = _q
        q[250:500, 1] = _q
        q[500:750, 2] = _q
        q[750:1000, 3] = _q

        dq = 1.0
        # constant dq/q
        model = PolarisedReflectModel(s, dq_type="constant", dq=dq)
        c = model(q)

        # test single spin calculation
        csingle = model.model(_q, spin=SpinChannel.UP_UP)
        assert_allclose(csingle, c[:250])

        # check that shortcut works if there's only NSF signal being requested
        s_nsf = air | l2 | back
        qq_nsf = np.r_[q[:250], q[750:]]
        model_nsf = PolarisedReflectModel(s_nsf, dq_type="constant", dq=dq)

        # only NSF channels are calculated here, shortcut is taken
        R = model_nsf(qq_nsf)
        # this has q entries for SF channels, so the shortcut isn't used
        R1 = model_nsf(q)
        assert_allclose(R, np.r_[R1[:250], R1[750:]])

        # check we have a problem if a row has more than one finite value
        q[0, 1] = 0.1
        with pytest.raises(
            RuntimeError, match="For PolarisedReflectModel.model"
        ):
            model(q)
        q[0, 1] = np.nan

        # check we have a problem if x isn't (N, 4)
        with pytest.raises(
            RuntimeError, match="For PolarisedReflectModel.model"
        ):
            model(np.geomspace(0.01, 0.2, 250))

        # pointwise
        model = PolarisedReflectModel(s, dq_type="pointwise", quad_order=201)
        q_err = dq / 100 * q
        p = model(q, x_err=q_err)
        assert_allclose(c, p, rtol=0.04)

        with pytest.raises(
            RuntimeError, match="x_err.shape and x.shape should"
        ):
            model(q, x_err=q_err[:, 0])

    @pytest.mark.parametrize("q_offsets", [0.002, [0.001, 0, 0, 0.003]])
    @pytest.mark.parametrize("dq_type", ["constant", "pointwise"])
    def test_PolarisedReflectModel_q_offsets(self, q_offsets, dq_type):
        # q_offsets should be applied irrespective of which spin channels are
        # requested.
        s = SLD(0.0) | MagneticSlab(200, 4, 3, 1, 90) | SLD(2.07)(0, 3)
        model = PolarisedReflectModel(
            s, dq_type=dq_type, q_offsets=q_offsets, bkgs=0
        )

        _q = np.geomspace(0.01, 0.2, 50)
        q = np.full((100, 4), np.nan)
        q[:50, 0] = _q
        q[50:, 3] = _q
        nsf = model(q, x_err=0.05 * q)

        # NSF reflectivity is an unpolarised calculation with nuclear +/-
        # magnetic SLD
        offsets = np.broadcast_to(q_offsets, 4)
        for spin, sld, offset, r in [
            (SpinChannel.UP_UP, 5.0, offsets[0], nsf[:50]),
            (SpinChannel.DOWN_DOWN, 3.0, offsets[3], nsf[50:]),
        ]:
            s_nsf = SLD(0.0) | SLD(sld)(200, 3) | SLD(2.07)(0, 3)
            expected = ReflectModel(
                s_nsf, dq_type=dq_type, q_offset=offset, bkg=0
            )(_q, x_err=0.05 * _q)
            assert_allclose(r, expected)

            # single spin channel
            single = model.model(_q, x_err=0.05 * _q, spin=spin)
            assert_allclose(single, expected, rtol=1e-6)

    def test_PolarisedReflectModel_Aguide(self):
        # reversing the applied field swaps the UU and DD channels
        s = SLD(0.0) | MagneticSlab(200, 4, 3, 1, 90) | SLD(2.07)(0, 3)
        q = np.geomspace(0.01, 0.2, 50)
        slabs = s.slabs()[:, [0, 1, 2, 3, 5, 6]]
        up, down = SpinChannel.UP_UP, SpinChannel.DOWN_DOWN

        m270 = PolarisedReflectModel(s, dq=0, bkgs=0)
        m90 = PolarisedReflectModel(s, dq=0, bkgs=0, Aguide=90)
        uu = m90.model(q, spin=up)
        assert_allclose(
            uu, reflectivity(q, slabs, dq=0, spin=up, Aguide=90), rtol=1e-6
        )
        assert_allclose(uu, m270.model(q, spin=down), rtol=1e-6)

        # memoised reflectivity shouldn't be used if Aguide changes
        m90.Aguide = 270
        assert_allclose(
            m90.model(q, spin=up), m270.model(q, spin=up), rtol=1e-6
        )

    def test_PolarisedReflectModel_single_parameters(self):
        # Parameters provided by the user should be used by the model
        s = SLD(0.0) | MagneticSlab(200, 4, 3, 1, 90) | SLD(2.07)(0, 3)
        scale = Parameter(0.9, vary=True, bounds=(0.8, 1.1))
        bkg = Parameter(1e-6, vary=True, bounds=(0, 1e-5))
        q_offset = Parameter(0.001, vary=True, bounds=(-0.002, 0.002))

        model = PolarisedReflectModel(
            s, scales=scale, bkgs=bkg, q_offsets=q_offset
        )
        assert model.scale is scale
        assert model.bkg is bkg
        assert model.q_offset is q_offset
        assert len(model.parameters.varying_parameters()) == 3

    def test_repr_PolarisedReflectModel(self):
        air = SLD(0.0)
        l1 = MagneticSlab(200, 4, 0, 1, 180)
        back = MagneticSlab(0, 4, 0, 0, 90)
        s = air | l1 | back
        p = PolarisedReflectModel(s)
        q = eval(repr(p))
        x = np.full((1000, 4), np.nan)
        x[:500, 0] = np.geomspace(0.01, 0.2, 500)
        x[500:, 1] = np.geomspace(0.01, 0.2, 500)
        q(x)

    def test_repr_ReflectModel(self):
        p = SLD(0.0)
        q = SLD(2.07)
        s = p(0, 0) | q(0, 3)
        model = ReflectModel(s, scale=0.99, bkg=1e-8, q_offset=0.002)
        r = eval(repr(model))

        x = np.linspace(0.005, 0.3, 1000)
        assert_equal(r(x), model(x))

    def test_q_offset(self):
        p = SLD(0.0)
        q = SLD(2.07)
        s = p(0, 0) | q(0, 3)
        model = ReflectModel(s, scale=0.99, bkg=1e-8, q_offset=0.002)
        model2 = ReflectModel(s, scale=0.99, bkg=1e-8, q_offset=0.0)

        x = np.linspace(0.01, 0.2, 3)
        assert_equal(model(x - 0.002), model2(x))

    def test_FresnelTransform(self):
        t = FresnelTransform(2.07, 6.36, dq=5)

        slabs = np.array([[0, 2.07, 0, 0], [0, 6.36, 0, 0]])

        q = np.linspace(0.01, 1.0, 1000)
        r = reflectivity(q, slabs, dq=5)

        rt, et = t(q, r)
        assert_almost_equal(rt, 1.0)

        # test errors are transformed
        rt, et = t(q, r, y_err=1.0)
        assert_almost_equal(et, 1.0 / r)

        # check that you can use an SLD object
        t = FresnelTransform(SLD(2.07), SLD(6.36), dq=5)
        rt, et = t(q, r)
        assert_almost_equal(rt, 1.0)

        # reconstitute a repr'd transform and check it works
        s = repr(t)
        st = eval(s)
        rt, et = st(q, r)
        assert_almost_equal(rt, 1.0)


class Wrapper_fn:
    def __init__(self, fn, w):
        self.fn = fn
        self.w = w

    def __call__(self, x):
        assert len(x.shape) == 1
        return self.fn(x, self.w, threads=1)


class Wrapper_fn2:
    def __init__(self, fn, w):
        self.fn = fn
        self.w = w

    def __call__(self, x):
        assert len(x.shape) == 1
        return self.fn(x, self.w)
