"""Our UAV visual geo-localisation solution.

The entry points are the executables one level up: `code/run` (the serve
protocol, interface/SPEC.md section 3) and `code/preprocess` (the optional
map preprocessing, section 4). Both are thin: they own the protocol, this
package owns the method.

Nothing here may import a GPU library at module import time. `code/run`
must reach its READY line even when a heavy dependency is missing, so
cv2/torch imports live inside the functions that need them.
"""

__all__ = ["camera", "cfog", "config", "io", "multicrop", "uav_query", "samf_embed", "sat_tiles"]
