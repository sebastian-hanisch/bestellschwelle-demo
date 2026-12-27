"""Gleichungssystem der stationären Verteilung: gleiche Lösung wie np.linalg.solve, aber nie mehr als 99 Unbekannte an LAPACK.

Ab 100 Unbekannten verteilt OpenBLAS die Lösung auf alle Kerne; die App löst beim ersten Aufruf einige tausend solcher Systeme und brauchte dadurch
unter Last Minuten statt Sekunden. Geprüft wird die Größe, nicht die Zeit (die hängt am Rechner)."""

import os

import numpy as np
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import bsw_evaluation as ev
import bsw_policy as P

APP_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")
TIMEOUT = int(os.environ.get("APPTEST_TIMEOUT", "300"))


def test_solve_unthreaded_pivots_and_equals_numpy():
    rng = np.random.default_rng(3)
    A = rng.random((103, 103))
    A[0, 0] = A[1, 1] = 0.0  # ohne Zeilenvertauschung wäre der erste Gauß-Schritt nicht möglich
    b = rng.random(103)
    A0, b0 = A.copy(), b.copy()
    np.testing.assert_allclose(P.solve_unthreaded(A, b), np.linalg.solve(A, b), rtol=1e-9, atol=1e-9)
    assert (A == A0).all() and (b == b0).all()


@pytest.mark.parametrize("Q, s, S", [(40, 4, 5), (40, -14, 45), (10, 30, 54), (10, 38, 68), (40, -41, -41)])
def test_stationary_distribution_equals_the_full_system(Q, s, S):
    """Base-Stock, weiter Abstand, greifende Bestellgrenze, Ziel über der oberen Grenze und „nie bestellen“ (alle Masse an der unteren Grenze)."""
    model = ev.model_for(1, 9, Q)
    q = P.pol_sS(model, s, S)
    A = np.eye(model.n) - model.B[np.arange(model.n) + q].T
    A[-1, :] = 1.0
    b = np.zeros(model.n)
    b[-1] = 1.0
    full = np.maximum(np.linalg.solve(A, b), 0.0)
    P._PI_CACHE.clear()
    pi = P.stationary_distribution(model, q)
    np.testing.assert_allclose(pi, full / full.sum(), rtol=0, atol=1e-13)
    if s < model.spec.zmin:
        assert pi[0] == pytest.approx(1.0)


def test_app_never_passes_100_or_more_unknowns_to_lapack(monkeypatch):
    sizes = []
    solve = np.linalg.solve

    def record(a, b):
        sizes.append(len(b))
        return solve(a, b)

    monkeypatch.setattr(np.linalg, "solve", record)
    P._PI_CACHE.clear()
    ev._TABLES.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP_PATH, default_timeout=TIMEOUT)
    at.run(timeout=TIMEOUT)
    assert not at.exception, [str(e) for e in at.exception]
    assert len(sizes) > 1000  # die Aufzählung aller Paare wurde wirklich gerechnet
    assert max(sizes) < 100
