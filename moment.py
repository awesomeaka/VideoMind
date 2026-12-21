"""Shared video timestamps and fixed-window ranking for demo and evaluation."""
import av


def frames(video, start=0):
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        origin = stream.start_time or 0
        if start:
            src.seek(origin + int(start / stream.time_base), stream=stream)
        for frame in src.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - origin) * stream.time_base)
            if t >= start:
                yield t, frame, float(frame.duration * stream.time_base) or 1 / float(stream.average_rate or 25)


def rank(times, scores, duration, k, window=5):
    # Keep the highest-scoring frame in each fixed window.
    best = {}
    for t, score in zip(times, scores, strict=True):
        start = int(t // window) * window
        if start not in best or score > best[start]["score"]:
            best[start] = dict(start=start, end=min(start + window, duration),
                               keyframe=t, score=score)
    return sorted(best.values(), key=lambda x: -x["score"])[:k]
