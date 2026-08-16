"""
Quaternion math, ported faithfully from KEmulator's
``emulator/graphics3D/Quaternion.java``.

The class follows the same in-place mutation semantics as the original Java
implementation (e.g. ``slerp`` / ``squad`` / ``log`` / ``exp`` write their
result into ``self``) so the animation engine produces identical output.
"""

import math


class Quaternion:
    __slots__ = ("x", "y", "z", "w")

    def __init__(self, x=0.0, y=0.0, z=0.0, w=1.0):
        if isinstance(x, Quaternion):
            self.x, self.y, self.z, self.w = x.x, x.y, x.z, x.w
        elif isinstance(x, (list, tuple)):
            self.x, self.y, self.z, self.w = x[0], x[1], x[2], x[3]
        else:
            self.x, self.y, self.z, self.w = x, y, z, w

    # -- construction helpers -------------------------------------------------
    def copy(self):
        return Quaternion(self.x, self.y, self.z, self.w)

    def set(self, q):
        """Copy from another Quaternion or a 4 element sequence."""
        if isinstance(q, Quaternion):
            self.x, self.y, self.z, self.w = q.x, q.y, q.z, q.w
        else:
            self.x, self.y, self.z, self.w = q[0], q[1], q[2], q[3]
        return self

    def set_identity(self):
        self.x = self.y = self.z = 0.0
        self.w = 1.0
        return self

    def normalize(self):
        n = self.x * self.x + self.y * self.y + self.z * self.z + self.w * self.w
        if n > 1.0e-5:
            s = 1.0 / math.sqrt(n)
            self.x *= s
            self.y *= s
            self.z *= s
            self.w *= s
        else:
            self.x = self.y = self.z = 0.0
            self.w = 1.0
        return self

    def set_angle_axis(self, angle, ax, ay, az):
        """Build a unit quaternion from an (angle in degrees, axis) pair."""
        length = math.sqrt(ax * ax + ay * ay + az * az)
        if length > 1.0e-12:
            inv = 1.0 / length
            ax *= inv
            ay *= inv
            az *= inv
            half = math.radians(0.5 * angle)
            s = math.sin(half)
            self.x = s * ax
            self.y = s * ay
            self.z = s * az
            self.w = math.cos(half)
        else:
            self.set_identity()
        return self

    def get_angle_axis(self, out):
        """Write (angle_deg, x, y, z) into *out* (length >= 4)."""
        self.normalize()
        n = 1.0 - self.w * self.w
        if n > 1.0e-5:
            s = math.sqrt(n)
            out[1] = self.x / s
            out[2] = self.y / s
            out[3] = self.z / s
        else:
            out[1] = out[2] = 0.0
            out[3] = 1.0
        out[0] = math.degrees(math.acos(self.w) * 2.0)
        return out

    # -- arithmetic -----------------------------------------------------------
    def dot(self, q):
        return self.x * q.x + self.y * q.y + self.z * q.z + self.w * q.w

    def mul(self, q):
        """Hamilton product: ``self = self * q`` (in place)."""
        ox, oy, oz, ow = self.x, self.y, self.z, self.w
        self.w = ow * q.w - ox * q.x - oy * q.y - oz * q.z
        self.x = ow * q.x + ox * q.w + oy * q.z - oz * q.y
        self.y = ow * q.y - ox * q.z + oy * q.w + oz * q.x
        self.z = ow * q.z + ox * q.y - oy * q.x + oz * q.w
        return self

    def mul_scalar(self, s):
        self.x *= s
        self.y *= s
        self.z *= s
        self.w *= s
        return self

    def add(self, q):
        self.x += q.x
        self.y += q.y
        self.z += q.z
        self.w += q.w
        return self

    def sub(self, q):
        self.x -= q.x
        self.y -= q.y
        self.z -= q.z
        self.w -= q.w
        return self

    def conjugate(self, q=None):
        if q is None:
            self.x = -self.x
            self.y = -self.y
            self.z = -self.z
            return self
        self.x = -q.x
        self.y = -q.y
        self.z = -q.z
        self.w = q.w
        return self

    def log(self):
        """Replace ``self`` with its logarithm (assumes a unit quaternion)."""
        r = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        if r > 1.0e-5:
            s = math.atan2(r, self.w) / r
            self.x = s * self.x
            self.y = s * self.y
            self.z = s * self.z
        else:
            self.x = self.y = self.z = 0.0
        self.w = 0.0
        return self

    def exp(self):
        """Replace ``self`` with its exponential (result is a unit quaternion)."""
        r = math.sqrt(self.x * self.x + self.y * self.y + self.z * self.z)
        if r > 1.0e-5:
            s = math.sin(r) / r
            self.x = s * self.x
            self.y = s * self.y
            self.z = s * self.z
            self.w = math.cos(r)
        else:
            self.x = self.y = self.z = 0.0
            self.w = 1.0
        return self

    def log_diff(self, qa, qb):
        """``self = log(qa^-1 * qb)``."""
        self.set(qa)
        self.conjugate(self)
        self.mul(qb)
        self.log()
        return self

    def slerp(self, t, qa, qb):
        """Spherical linear interpolation. ``self = slerp(t, qa, qb)``."""
        dot = qa.dot(qb)
        if dot + 1.0 > 1.0e-5:
            if 1.0 - dot > 1.0e-5:
                theta = math.acos(dot)
                sin = math.sin(theta)
                w1 = math.sin((1.0 - t) * theta) / sin
                w2 = math.sin(t * theta) / sin
            else:
                w1 = 1.0 - t
                w2 = t
            self.x = w1 * qa.x + w2 * qb.x
            self.y = w1 * qa.y + w2 * qb.y
            self.z = w1 * qa.z + w2 * qb.z
            self.w = w1 * qa.w + w2 * qb.w
        else:
            self.x = -qa.y
            self.y = qa.x
            self.z = -qa.w
            self.w = qa.z
            w1 = math.sin((1.0 - t) * math.pi / 2.0)
            w2 = math.sin(t * math.pi / 2.0)
            self.x = w1 * qa.x + w2 * self.x
            self.y = w1 * qa.y + w2 * self.y
            self.z = w1 * qa.z + w2 * self.z
        return self

    def squad(self, t, q1, a, b, q2):
        """Spherical cubic interpolation using two control quaternions."""
        tmp1 = Quaternion()
        tmp2 = Quaternion()
        tmp1.slerp(t, q1, q2)
        tmp2.slerp(t, a, b)
        self.slerp(2.0 * t * (1.0 - t), tmp1, tmp2)
        return self

    def __repr__(self):
        return "Quaternion(x={:.4f}, y={:.4f}, z={:.4f}, w={:.4f})".format(
            self.x, self.y, self.z, self.w
        )
