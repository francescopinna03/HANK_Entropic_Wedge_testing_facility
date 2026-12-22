"""Helper functions for the HANK incidence experiments."""
import numpy as np

BLOBS = {
    "model.py": "5583912cc7ae1b01f82603d780bd0252aa99caf7",
    "closure.py": "90499d27ce820ab588299739a658a07759d83aa9",
    "data/survey_labour.csv": "ac352eb33901232b44f1dc86bf1b5c685ec0f9f5",
}


def monetary_reference(m, ge, ss, masks, shock):
    # The GE solver needs two blocks of the consumption Jacobian only.
    zero = np.zeros(m.T)
    no_tilt = np.zeros((2, m.T))
    jc = {}
    step = 1e-5
    for name in ("r", "x"):
        cols = []
        for bump in step * np.eye(m.T):
            rate = bump if name == "r" else zero
            income = bump if name == "x" else zero
            consumption = ge.hank_outputs(ss, rate, income, zero, no_tilt, masks)[2]
            cols.append((consumption - ss["C"]) / step)
        jc[name] = np.stack(cols, axis=1)
    result = ge.hank_transition(ss, shock, no_tilt, masks, jc, tol=1e-11)
    if not result[-1] < 1e-9:
        raise ArithmeticError("Reference did not converge")
    return jc, result
