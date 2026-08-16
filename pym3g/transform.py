"""
4x4 affine transform math, ported faithfully from KEmulator's
``emulator/graphics3D/Transform3D.java`` and ``G3DUtils.Invert4x4``.

The matrix is stored row-major as a flat list of 16 floats, exactly like the
``m_matrix`` field in the original Java implementation. All operations use the
same index arithmetic so the result is bit-for-bit identical to KEmulator.
"""

from pym3g.quaternion import Quaternion


class Transform:
    def __init__(self, values=None):
        if values is None:
            self.m = [1.0, 0.0, 0.0, 0.0,
                      0.0, 1.0, 0.0, 0.0,
                      0.0, 0.0, 1.0, 0.0,
                      0.0, 0.0, 0.0, 1.0]
        elif isinstance(values, Transform):
            self.m = list(values.m)
        elif len(values) == 16:
            self.m = list(values)
        else:
            raise ValueError("Transform must be initialised from 16 values.")

    # -- basic access ---------------------------------------------------------
    def set_identity(self):
        self.m = [1.0, 0.0, 0.0, 0.0,
                  0.0, 1.0, 0.0, 0.0,
                  0.0, 0.0, 1.0, 0.0,
                  0.0, 0.0, 0.0, 1.0]
        return self

    def set(self, t):
        if isinstance(t, Transform):
            self.m = list(t.m)
        elif len(t) == 16:
            self.m = list(t)
        else:
            raise ValueError("set() needs 16 values")
        return self

    def copy(self):
        return Transform(self.m)

    def get(self, out):
        if len(out) < 16:
            raise ValueError("output needs 16 elements")
        out[0:16] = self.m
        return out

    # -- composition ----------------------------------------------------------
    @staticmethod
    def _compose(left, right):
        """Replicates ``Transform3D.postMultiply`` index arithmetic."""
        R = [0.0] * 16
        for col in range(4):
            for row in range(4):
                s = 0.0
                for k in range(4):
                    s += left[col * 4 + k] * right[row * 4 + k]
                R[row * 4 + col] = s
        return R

    def post_multiply(self, other):
        """``this = other * this`` (mirrors ``Transform.postMultiply``)."""
        self.m = self._compose(other.m, self.m)
        return self

    def pre_multiply(self, other):
        """``this = this * other`` (mirrors ``Transform.preMultiply``)."""
        self.m = self._compose(self.m, other.m)
        return self

    def post_translate(self, x, y, z):
        m = self.m
        m[3] += m[0] * x + m[1] * y + m[2] * z
        m[7] += m[4] * x + m[5] * y + m[6] * z
        m[11] += m[8] * x + m[9] * y + m[10] * z
        m[15] += m[12] * x + m[13] * y + m[14] * z
        return self

    def post_scale(self, x, y, z):
        m = self.m
        m[0] *= x; m[1] *= y; m[2] *= z
        m[4] *= x; m[5] *= y; m[6] *= z
        m[8] *= x; m[9] *= y; m[10] *= z
        m[12] *= x; m[13] *= y; m[14] *= z
        return self

    def post_rotate_quat(self, x, y, z, w):
        q = Quaternion(x, y, z, w).normalize()
        xx, yy, zz = q.x * q.x, q.y * q.y, q.z * q.z
        r = [0.0] * 16
        r[0] = 1.0 - 2.0 * (yy + zz)
        r[1] = 2.0 * (q.x * q.y - q.z * q.w)
        r[2] = 2.0 * (q.x * q.z + q.y * q.w)
        r[4] = 2.0 * (q.x * q.y + q.z * q.w)
        r[5] = 1.0 - 2.0 * (xx + zz)
        r[6] = 2.0 * (q.y * q.z - q.x * q.w)
        r[8] = 2.0 * (q.x * q.z - q.y * q.w)
        r[9] = 2.0 * (q.y * q.z + q.x * q.w)
        r[10] = 1.0 - 2.0 * (xx + yy)
        r[15] = 1.0
        self.m = self._compose(r, self.m)
        return self

    def post_rotate(self, angle, x, y, z):
        q = Quaternion().set_angle_axis(angle, x, y, z)
        return self.post_rotate_quat(q.x, q.y, q.z, q.w)

    # -- inversion ------------------------------------------------------------
    def invert(self):
        """In-place inverse, replicating ``G3DUtils.Invert4x4`` exactly."""
        var0 = self.m
        var2 = [0.0] * 16
        for i in range(4):
            var2[i + 0] = var0[i * 4 + 0]
            var2[i + 4] = var0[i * 4 + 1]
            var2[i + 8] = var0[i * 4 + 2]
            var2[i + 12] = var0[i * 4 + 3]
        var1 = [0.0] * 12
        var3 = [0.0] * 16

        var1[0] = var2[10] * var2[15]
        var1[1] = var2[11] * var2[14]
        var1[2] = var2[9] * var2[15]
        var1[3] = var2[11] * var2[13]
        var1[4] = var2[9] * var2[14]
        var1[5] = var2[10] * var2[13]
        var1[6] = var2[8] * var2[15]
        var1[7] = var2[11] * var2[12]
        var1[8] = var2[8] * var2[14]
        var1[9] = var2[10] * var2[12]
        var1[10] = var2[8] * var2[13]
        var1[11] = var2[9] * var2[12]
        var3[0] = var1[0] * var2[5] + var1[3] * var2[6] + var1[4] * var2[7]
        var3[0] -= var1[1] * var2[5] + var1[2] * var2[6] + var1[5] * var2[7]
        var3[1] = var1[1] * var2[4] + var1[6] * var2[6] + var1[9] * var2[7]
        var3[1] -= var1[0] * var2[4] + var1[7] * var2[6] + var1[8] * var2[7]
        var3[2] = var1[2] * var2[4] + var1[7] * var2[5] + var1[10] * var2[7]
        var3[2] -= var1[3] * var2[4] + var1[6] * var2[5] + var1[11] * var2[7]
        var3[3] = var1[5] * var2[4] + var1[8] * var2[5] + var1[11] * var2[6]
        var3[3] -= var1[4] * var2[4] + var1[9] * var2[5] + var1[10] * var2[6]
        var3[4] = var1[1] * var2[1] + var1[2] * var2[2] + var1[5] * var2[3]
        var3[4] -= var1[0] * var2[1] + var1[3] * var2[2] + var1[4] * var2[3]
        var3[5] = var1[0] * var2[0] + var1[7] * var2[2] + var1[8] * var2[3]
        var3[5] -= var1[1] * var2[0] + var1[6] * var2[2] + var1[9] * var2[3]
        var3[6] = var1[3] * var2[0] + var1[6] * var2[1] + var1[11] * var2[3]
        var3[6] -= var1[2] * var2[0] + var1[7] * var2[1] + var1[10] * var2[3]
        var3[7] = var1[4] * var2[0] + var1[9] * var2[1] + var1[10] * var2[2]
        var3[7] -= var1[5] * var2[0] + var1[8] * var2[1] + var1[11] * var2[2]
        var1[0] = var2[2] * var2[7]
        var1[1] = var2[3] * var2[6]
        var1[2] = var2[1] * var2[7]
        var1[3] = var2[3] * var2[5]
        var1[4] = var2[1] * var2[6]
        var1[5] = var2[2] * var2[5]
        var1[6] = var2[0] * var2[7]
        var1[7] = var2[3] * var2[4]
        var1[8] = var2[0] * var2[6]
        var1[9] = var2[2] * var2[4]
        var1[10] = var2[0] * var2[5]
        var1[11] = var2[1] * var2[4]
        var3[8] = var1[0] * var2[13] + var1[3] * var2[14] + var1[4] * var2[15]
        var3[8] -= var1[1] * var2[13] + var1[2] * var2[14] + var1[5] * var2[15]
        var3[9] = var1[1] * var2[12] + var1[6] * var2[14] + var1[9] * var2[15]
        var3[9] -= var1[0] * var2[12] + var1[7] * var2[14] + var1[8] * var2[15]
        var3[10] = var1[2] * var2[12] + var1[7] * var2[13] + var1[10] * var2[15]
        var3[10] -= var1[3] * var2[12] + var1[6] * var2[13] + var1[11] * var2[15]
        var3[11] = var1[5] * var2[12] + var1[8] * var2[13] + var1[11] * var2[14]
        var3[11] -= var1[4] * var2[12] + var1[9] * var2[13] + var1[10] * var2[14]
        var3[12] = var1[2] * var2[10] + var1[5] * var2[11] + var1[1] * var2[9]
        var3[12] -= var1[4] * var2[11] + var1[0] * var2[9] + var1[3] * var2[10]
        var3[13] = var1[8] * var2[11] + var1[0] * var2[8] + var1[7] * var2[10]
        var3[13] -= var1[6] * var2[10] + var1[9] * var2[11] + var1[1] * var2[8]
        var3[14] = var1[6] * var2[9] + var1[11] * var2[11] + var1[3] * var2[8]
        var3[14] -= var1[10] * var2[11] + var1[2] * var2[8] + var1[7] * var2[9]
        var3[15] = var1[10] * var2[10] + var1[4] * var2[8] + var1[9] * var2[9]
        var3[15] -= var1[8] * var2[9] + var1[11] * var2[10] + var1[5] * var2[8]

        det = (var2[0] * var3[0] + var2[1] * var3[1]
               + var2[2] * var3[2] + var2[3] * var3[3])
        if abs(det) < 1e-12:
            raise ArithmeticError("Transform.invert(): singular matrix")
        inv = 1.0 / det
        for i in range(16):
            self.m[i] = var3[i] * inv
        return self

    def transpose(self):
        m = self.m
        m[1], m[4] = m[4], m[1]
        m[2], m[8] = m[8], m[2]
        m[3], m[12] = m[12], m[3]
        m[6], m[9] = m[9], m[6]
        m[7], m[13] = m[13], m[7]
        m[11], m[14] = m[14], m[11]
        return self

    # -- transforming points --------------------------------------------------
    def transform(self, vec):
        """Transform an array of 4 element vectors in place."""
        m = self.m
        for i in range(0, len(vec), 4):
            x = m[0] * vec[i] + m[1] * vec[i + 1] + m[2] * vec[i + 2] + m[3] * vec[i + 3]
            y = m[4] * vec[i] + m[5] * vec[i + 1] + m[6] * vec[i + 2] + m[7] * vec[i + 3]
            z = m[8] * vec[i] + m[9] * vec[i + 1] + m[10] * vec[i + 2] + m[11] * vec[i + 3]
            w = m[12] * vec[i] + m[13] * vec[i + 1] + m[14] * vec[i + 2] + m[15] * vec[i + 3]
            vec[i], vec[i + 1], vec[i + 2], vec[i + 3] = x, y, z, w
        return vec

    def transform_point(self, x, y, z, w=1.0):
        m = self.m
        return (
            m[0] * x + m[1] * y + m[2] * z + m[3] * w,
            m[4] * x + m[5] * y + m[6] * z + m[7] * w,
            m[8] * x + m[9] * y + m[10] * z + m[11] * w,
            m[12] * x + m[13] * y + m[14] * z + m[15] * w,
        )

    def __repr__(self):
        m = self.m
        return ("Transform([\n"
                "  {!r},\n  {!r},\n  {!r},\n  {!r}\n])".format(
                    m[0:4], m[4:8], m[8:12], m[12:16]))

    def __eq__(self, other):
        if not isinstance(other, Transform):
            return NotImplemented
        return all(abs(a - b) < 1e-9 for a, b in zip(self.m, other.m))

    def __hash__(self):
        return hash(tuple(self.m))
