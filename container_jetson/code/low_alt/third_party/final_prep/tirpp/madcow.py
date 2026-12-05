"""low_alt: MaDCoW through the torch-free port (low_alt/madcow_np.py), not the delivered torch implementation.

The delivered final_prep/tirpp/madcow.py needs torch.optim.LBFGS. madcow_np.MaDCoWWarper has the same constructor and
methods and, with numerics="auto" on the Jetson, reproduces torch's results bit for bit there (see low_alt CHANGELOG 1.1.0).
Same numbers either way: nothing else in final_prep changes.
"""
from low_alt.madcow_np import MaDCoWWarper  # noqa: F401
