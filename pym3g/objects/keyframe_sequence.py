"""Keyframe Sequence Class"""

from struct import unpack, pack
from pym3g.util import obj2str, const2str
from pym3g.objects.object3d import Object3D


class KeyframeSequence(Object3D):
    """
    Encapsulates animation data as a sequence of time-stamped, vector-valued keyframes
    """

    CONSTANT = 192
    LINEAR = 176
    LOOP = 193
    SLERP = 177
    SPLINE = 178
    SQUAD = 179
    STEP = 180

    HAS_REFS = False
    
    def __init__(self):
        super().__init__()
        self.interpolation: int  = None
        self.repeat_mode: int  = None
        self.encoding: int  = None
        self.duration: int  = None
        self.valid_range_first: int  = None
        self.valid_range_last: int  = None
        self.component_count: int  = None
        self.keyframe_count: int = None
        self.time: list[int] = []
        self.vector_value: list[list] = []
        self.vector_bias: list[float] = []
        self.vector_scale: list[float] = []
        # Animation sampling cache
        self._dirty: bool = False
        self._V = None
        self._in_tan = None
        self._out_tan = None
        self._a = None
        self._b = None

    def __str__(self):
        return obj2str(
            "KeyframeSequence",
            [
                ("Interpolation", const2str(self.interpolation) + " (%d)" % self.interpolation),
                ("Repeat Mode", const2str(self.repeat_mode) + " (%d)" % self.repeat_mode),
                ("Encoding", self.encoding),
                ("Duration", self.duration),
                ("Valid Range First", self.valid_range_first),
                ("Valid Range Last", self.valid_range_last),
                ("Component Count", self.component_count),
                ("Keyframe Count", self.keyframe_count),
                ("Time", "Array of %d items"%len(self.time)),
                ("Vector Value", "Array of %d items"%len(self.vector_value)),
                ("Vector Bias", "Array of %d items"%len(self.vector_bias)),
                ("Vector Scale", "Array of %d items"%len(self.vector_scale)),
            ],
        ) + super().inherited_str()

    def read(self, reader, objects=None):
        super().read(reader, objects)
        (
            self.interpolation,
            self.repeat_mode,
            self.encoding,
            self.duration,
            self.valid_range_first,
            self.valid_range_last,
            self.component_count,
            self.keyframe_count,
        ) = unpack("<3B5I", reader.read(23))
        if self.encoding == 0:
            for _ in range(self.keyframe_count):
                self.time.append(unpack("<I", reader.read(4))[0])
                self.vector_value.append(
                    unpack(
                        "<%df"%self.component_count,
                        reader.read(4 * self.component_count),
                    )
                )
        elif self.encoding == 1:
            self.vector_bias = unpack(
                "<%df"%self.component_count, reader.read(4 * self.component_count)
            )
            self.vector_scale = unpack(
                "<%df"%self.component_count, reader.read(4 * self.component_count)
            )
            for _ in range(self.keyframe_count):
                self.time.append(unpack("<I", reader.read(4))[0])
                self.vector_value.append(
                    unpack(
                        "<%db"%self.component_count,
                        reader.read(self.component_count),
                    )
                )
        elif self.encoding == 2:
            self.vector_bias = unpack(
                "<%df"%self.component_count, reader.read(4 * self.component_count)
            )
            self.vector_scale = unpack(
                "<%df"%self.component_count, reader.read(4 * self.component_count)
            )
            for _ in range(self.keyframe_count):
                self.time.append(unpack("<I",reader.read(4))[0])
                self.vector_value.append(
                    unpack(
                        "<%dh"%self.component_count,
                        reader.read(2 * self.component_count),
                    )
                )

    def update_ref(self, objects):
        super().update_ref(objects)

    def write(self, writer):
        super().write(writer)
        writer.write(pack("<3B5I",
            self.interpolation,
            self.repeat_mode,
            self.encoding,
            self.duration,
            self.valid_range_first,
            self.valid_range_last,
            self.component_count,
            self.keyframe_count,
        ))
        if self.encoding == 0:
            for i in range(self.keyframe_count):
                writer.write(pack("<I", self.time[i]))
                writer.write(
                    pack(
                        "<%df"%self.component_count,
                        *self.vector_value[i],
                    )
                )
        elif self.encoding == 1:
            writer.write(pack("<%df"%self.component_count, *self.vector_bias))
            writer.write(pack("<%df"%self.component_count, *self.vector_scale))

            for i in range(self.keyframe_count):
                writer.write(pack("<I", self.time[i]))
                writer.write(
                    pack(
                        "<%db"%self.component_count,
                        *self.vector_value[i]
                    )
                )
        elif self.encoding == 2:
            writer.write(pack("<%df"%self.component_count, *self.vector_bias))
            writer.write(pack("<%df"%self.component_count, *self.vector_scale))

            for i in range(self.keyframe_count):
                writer.write(pack("<I", self.time[i]))
                writer.write(
                    pack(
                        "<%dh"%self.component_count,
                        *self.vector_value[i]
                    )
                )

    # -- sampling / animation evaluation -------------------------------------
    # Repeat modes
    CONSTANT = 192
    LOOP = 193

    def _decoded_values(self):
        """Return keyframe values as a [keyframe_count][component_count] list of
        floats, decoding delta encodings (1/2) using the stored bias/scale."""
        if getattr(self, "_V", None) is not None:
            return self._V
        V = []
        if self.encoding == 0:
            for row in self.vector_value:
                V.append([float(v) for v in row])
        elif self.encoding == 1:
            for row in self.vector_value:
                V.append([self.vector_bias[i] + self.vector_scale[i] * (row[i] / 255.0)
                          for i in range(self.component_count)])
        elif self.encoding == 2:
            for row in self.vector_value:
                V.append([self.vector_bias[i] + self.vector_scale[i] * (row[i] / 65535.0)
                          for i in range(self.component_count)])
        else:
            V = [[0.0] * self.component_count for _ in range(self.keyframe_count)]
        self._V = V
        return V

    def _keyframe_after(self, k):
        if k == self.valid_range_last:
            return self.valid_range_first
        if k == self.keyframe_count - 1:
            return 0
        return k + 1

    def _keyframe_before(self, k):
        if k == self.valid_range_first:
            return self.valid_range_last
        if k == 0:
            return self.keyframe_count - 1
        return k - 1

    def _time_delta(self, k):
        if k == self.valid_range_last:
            return (self.duration - self.time[self.valid_range_last]
                    + self.time[self.valid_range_first])
        return self.time[self._keyframe_after(k)] - self.time[k]

    def _validate(self):
        if self.duration <= 0:
            raise ValueError("KeyframeSequence.duration must be > 0 to sample")
        k = self.valid_range_first
        while True:
            if k == self.valid_range_last:
                self._dirty = True
                self._update_tangents()
                return
            nxt = 0 if k >= self.keyframe_count - 1 else k + 1
            if self.time[nxt] < self.time[k] or self.time[nxt] > self.duration:
                raise ValueError("KeyframeSequence keyframe times must be "
                                 "monotonically increasing and within duration")
            k = nxt

    def _update_tangents(self):
        if self.interpolation == KeyframeSequence.SPLINE:
            self._precalc_tangents()
        elif self.interpolation == KeyframeSequence.SQUAD:
            self._precalc_ab()

    def _incoming_tangent_scale(self, k):
        if (self.repeat_mode != KeyframeSequence.CONSTANT
                or (k != self.valid_range_first and k != self.valid_range_last)):
            before = self._keyframe_before(k)
            return 2.0 * self._time_delta(before) / (self._time_delta(k) + self._time_delta(before))
        return 0.0

    def _outgoing_tangent_scale(self, k):
        if (self.repeat_mode != KeyframeSequence.CONSTANT
                or (k != self.valid_range_first and k != self.valid_range_last)):
            before = self._keyframe_before(k)
            return 2.0 * self._time_delta(k) / (self._time_delta(before) + self._time_delta(k))
        return 0.0

    def _precalc_tangents(self):
        V = self._decoded_values()
        cc = self.component_count
        self._in_tan = [[0.0] * cc for _ in range(self.keyframe_count)]
        self._out_tan = [[0.0] * cc for _ in range(self.keyframe_count)]
        k = self.valid_range_first
        while True:
            before = V[self._keyframe_before(k)]
            after = V[self._keyframe_after(k)]
            in_s = self._incoming_tangent_scale(k)
            out_s = self._outgoing_tangent_scale(k)
            for i in range(cc):
                self._in_tan[k][i] = 0.5 * (after[i] - before[i]) * in_s
                self._out_tan[k][i] = 0.5 * (after[i] - before[i]) * out_s
            if self._keyframe_after(k) == self.valid_range_first:
                break
            k = self._keyframe_after(k)

    def _precalc_ab(self):
        from pym3g.quaternion import Quaternion
        V = self._decoded_values()
        self._a = [Quaternion() for _ in range(self.keyframe_count)]
        self._b = [Quaternion() for _ in range(self.keyframe_count)]
        q1 = Quaternion(); q2 = Quaternion(); q3 = Quaternion(); q4 = Quaternion()
        q5 = Quaternion(); q6 = Quaternion(); q7 = Quaternion()
        k = self.valid_range_first
        while True:
            q3.set(V[self._keyframe_before(k)])
            q1.set(V[k])
            q2.set(V[self._keyframe_after(k)])
            q4.set(V[self._keyframe_after(self._keyframe_after(k))])
            q7.log_diff(q1, q2)
            q6.log_diff(q3, q1)
            q7.add(q6)
            q7.mul_scalar(0.5)
            q5.set(q7)
            q5.mul_scalar(self._outgoing_tangent_scale(k))
            q6.log_diff(q3, q1)
            q6.sub(q5)
            q6.mul_scalar(0.5)
            q6.exp()
            self._a[k].set(q1)
            self._a[k].mul(q6)
            q5.set(q7)
            q5.mul_scalar(self._incoming_tangent_scale(k))
            q6.log_diff(q3, q1)
            q6.sub(q5)
            q6.mul_scalar(0.5)
            q6.exp()
            self._b[k].set(q1)
            self._b[k].mul(q6)
            if self._keyframe_after(k) == self.valid_range_first:
                break
            k = self._keyframe_after(k)

    @staticmethod
    def _spline(weight, a, b, in_t, out_t):
        w2 = weight * weight
        w3 = w2 * weight
        return ((2.0 * w3 - 3.0 * w2 + 1.0) * a
                + (-2.0 * w3 + 3.0 * w2) * b
                + (w3 - 2.0 * w2 + weight) * in_t
                + (w3 - w2) * out_t)

    def _linear_interp(self, out, weight, a, b, V):
        for i in range(self.component_count):
            out[i] = V[a][i] + weight * (V[b][i] - V[a][i])

    def _spline_interp(self, out, weight, a, b, V):
        for i in range(self.component_count):
            out[i] = self._spline(weight, V[a][i], V[b][i],
                                  self._in_tan[b][i], self._out_tan[a][i])

    def _slerp_interp(self, out, weight, a, b, V):
        from pym3g.quaternion import Quaternion
        qa = Quaternion(V[a])
        qb = Quaternion(V[b])
        q = Quaternion().slerp(weight, qa, qb)
        out[0:4] = [q.x, q.y, q.z, q.w]

    def _squad_interp(self, out, weight, a, b, V):
        from pym3g.quaternion import Quaternion
        q1 = Quaternion(V[a])
        q2 = Quaternion(V[b])
        q = Quaternion().squad(weight, q1, self._a[a], self._b[b], q2)
        out[0:4] = [q.x, q.y, q.z, q.w]

    def sample(self, sequence_time, out):
        """
        Sample the keyframe sequence at *sequence_time* and write the
        interpolated component values into *out* (mutated in place).

        Returns the number of sequence-time units until the next keyframe that
        could change the sampled value (mirrors
        ``KeyframeSequence.getSampleFrame`` in KEmulator).
        """
        if not getattr(self, "_dirty", False):
            self._validate()
        V = self._decoded_values()
        times = self.time
        cc = self.component_count

        if self.repeat_mode == KeyframeSequence.LOOP:
            if sequence_time < 0:
                sequence_time = (sequence_time % self.duration) + self.duration
            else:
                sequence_time = sequence_time % self.duration
            if sequence_time < times[self.valid_range_first]:
                sequence_time += self.duration
        else:
            if sequence_time < times[self.valid_range_first]:
                out[0:cc] = V[self.valid_range_first][:]
                delta = times[self.valid_range_first] - sequence_time
                return int(delta) if delta <= 2147483647.0 else 2147483647
            if sequence_time >= times[self.valid_range_last]:
                out[0:cc] = V[self.valid_range_last][:]
                return 2147483647

        k = self.valid_range_first
        while k != self.valid_range_last and times[self._keyframe_after(k)] <= sequence_time:
            k = self._keyframe_after(k)

        if sequence_time - times[k] >= 1.0e-5 and self.interpolation != KeyframeSequence.STEP:
            weight = (sequence_time - times[k]) / self._time_delta(k)
            nxt = self._keyframe_after(k)
            if self.interpolation == KeyframeSequence.LINEAR:
                self._linear_interp(out, weight, k, nxt, V)
            elif self.interpolation == KeyframeSequence.SLERP:
                self._slerp_interp(out, weight, k, nxt, V)
            elif self.interpolation == KeyframeSequence.SPLINE:
                self._spline_interp(out, weight, k, nxt, V)
            elif self.interpolation == KeyframeSequence.SQUAD:
                self._squad_interp(out, weight, k, nxt, V)
            else:
                raise ValueError("Invalid interpolation type %d" % self.interpolation)
            return 1
        else:
            out[0:cc] = V[k][:]
            if self.interpolation != KeyframeSequence.STEP:
                return 1
            return int(self._time_delta(k) - (sequence_time - times[k]))

    # getSampleFrame is the KEmulator name for the same operation.
    get_sample_frame = sample

    def reset_cache(self):
        """Drop cached decoded values / tangents (e.g. after editing values)."""
        self._V = None
        self._in_tan = None
        self._out_tan = None
        self._a = None
        self._b = None
        self._dirty = False