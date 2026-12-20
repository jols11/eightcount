from engine import extract, align
import sys, json, platform, resource

if __name__ == "__main__":
    results = []
    extract(sys.argv[1], 4)
    for hz in [4, 8]:
        clip = extract(sys.argv[1], hz)
        clip.pop("frames")
        results.append(dict(hz=hz, **clip))

    def fixture(offset):
        return [dict(t=i / 8 + offset, angles=[i * 2] * 8) for i in range(40)]

    tests = []
    for lag in [-0.5, 0.25, 1]:
        path = align(fixture(0), fixture(lag))
        tests.append(dict(lag=lag, max_error=max(abs(p["offset"] - lag) for p in path)))
    print(
        json.dumps(
            dict(
                host=platform.platform(),
                runs=results,
                synthetic=tests,
                maxrss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
            indent=2,
        )
    )
