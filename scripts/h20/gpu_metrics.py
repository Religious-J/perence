"""Optional, read-only NVML sidecar for one full H20 GPU.

Serve cached samples on loopback only. A stalled driver cannot block inference
or a scrape. Choose the GPU by its physical UUID, independent of CUDA ordinals.
"""

import argparse
import math
import re
import sys
import threading
import time

from aiohttp import web

INTERVAL = 5
STALE = 15
HELP = {
    "sample_age_seconds": "Age of the last successful device snapshot.",
    "sample_errors_total": "Failed NVML polling attempts.",
    "sample_ok": "One for a successful and fresh NVML poll.",
    "utilization_ratio": "Fraction of the NVML interval with a GPU kernel running.",
    "memory_busy_ratio": "Fraction of the NVML interval with device memory reads or writes.",
    "memory_total_bytes": "Physical GPU framebuffer size reported by NVML.",
    "memory_used_bytes": "Device-wide framebuffer use including other processes.",
    "clock_sm_hertz": "SM clock frequency.",
    "temperature_celsius": "GPU core temperature.",
    "power_watts": "Device power draw reported by NVML.",
    "power_limit_watts": "Enforced device power limit.",
    "uncorrected_ecc_errors_total": "Uncorrected ECC errors since the driver was loaded.",
}


def validate_uuid(value):
    if not re.fullmatch(r"GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", value):
        raise ValueError("expected the full GPU UUID from nvidia-smi")
    return value


def device(n, uuid):
    d = n.nvmlDeviceGetHandleByUUID(validate_uuid(uuid))
    if n.nvmlDeviceGetUUID(d) != uuid:
        raise ValueError("unexpected NVML device")
    try:
        if n.nvmlDeviceGetMigMode(d)[0] != 0:
            raise ValueError("this collector requires a full GPU")
    except n.NVMLError_NotSupported:
        pass
    return d


def sample(n, d):
    util = n.nvmlDeviceGetUtilizationRates(d)
    memory = n.nvmlDeviceGetMemoryInfo(d)
    if not (
        0 <= util.gpu <= 100
        and 0 <= util.memory <= 100
        and memory.total > 0
        and 0 <= memory.used <= memory.total
    ):
        raise ValueError("invalid NVML utilization or memory")
    data = {
        "utilization_ratio": util.gpu / 100,
        "memory_busy_ratio": util.memory / 100,
        "memory_total_bytes": memory.total,
        "memory_used_bytes": memory.used,
    }
    for name, read in (
        ("clock_sm_hertz", lambda: n.nvmlDeviceGetClockInfo(d, n.NVML_CLOCK_SM) * 1000000),
        ("temperature_celsius", lambda: n.nvmlDeviceGetTemperature(d, n.NVML_TEMPERATURE_GPU)),
        ("power_watts", lambda: n.nvmlDeviceGetPowerUsage(d) / 1000),
        ("power_limit_watts", lambda: n.nvmlDeviceGetEnforcedPowerLimit(d) / 1000),
        (
            "uncorrected_ecc_errors_total",
            lambda: n.nvmlDeviceGetTotalEccErrors(
                d, n.NVML_MEMORY_ERROR_TYPE_UNCORRECTED, n.NVML_VOLATILE_ECC
            ),
        ),
    ):
        try:
            data[name] = read()
        except n.NVMLError_NotSupported:
            continue
    if any(not math.isfinite(v) or v < 0 for v in data.values()):
        raise ValueError("invalid NVML reading")
    return data


class Cache:
    def __init__(self):
        self.lock = threading.Lock()
        self.at = None
        self.errors = 0
        self.values = None

    def publish(self, now, values):
        with self.lock:
            if values is None:
                self.errors += 1
                self.values = None
            else:
                self.at = now
                self.values = values.copy()

    def snapshot(self, now):
        with self.lock:
            result = {"sample_errors_total": self.errors, "sample_ok": 0}
            if self.at is not None:
                age = max(0, now - self.at)
                result["sample_age_seconds"] = age
                if self.values and age <= STALE:
                    result.update(self.values)
                    result["sample_ok"] = 1
            return result

    def render(self, now):
        lines = []
        for k, v in self.snapshot(now).items():
            name = "perence_gpu_" + k
            kind = "counter" if k.endswith("_total") else "gauge"
            lines.extend((f"# HELP {name} {HELP[k]}", f"# TYPE {name} {kind}", f"{name} {v}"))
        return "\n".join(lines) + "\n"


def make_app(cache):
    async def metrics(request):
        return web.Response(
            text=cache.render(time.monotonic()),
            headers={"Content-Type": "text/plain; version=0.0.4; charset=utf-8"},
        )

    async def ready(request):
        ok = cache.snapshot(time.monotonic())["sample_ok"]
        return web.Response(status=200 if ok else 503)

    async def live(request):
        return web.Response(status=200)

    app = web.Application()
    app.add_routes(
        [web.get("/metrics", metrics), web.get("/readyz", ready), web.get("/livez", live)]
    )
    return app


def poll(n, uuid, cache, stop):
    previous = None
    device_handle = None
    while not stop.is_set():
        try:
            if device_handle is None:
                device_handle = device(n, uuid)
            cache.publish(time.monotonic(), sample(n, device_handle))
            previous = None
        except (n.NVMLError, ValueError) as error:
            device_handle = None
            cache.publish(time.monotonic(), None)
            if previous != type(error):
                print(f"NVML poll failed ({type(error).__name__})", file=sys.stderr, flush=True)
            previous = type(error)
        stop.wait(INTERVAL)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--uuid", type=validate_uuid, required=True)
    cli.add_argument("--port", type=int, default=9401)
    cli.add_argument("--check", action="store_true", help="print one sample and exit")
    args = cli.parse_args()
    if not 1 <= args.port <= 65535:
        cli.error("invalid loopback port")
    import pynvml as n

    n.nvmlInit()
    store = Cache()
    stop = threading.Event()
    worker = threading.Thread(target=poll, args=(n, args.uuid, store, stop), daemon=True)
    try:
        first = sample(n, device(n, args.uuid))
        store.publish(time.monotonic(), first)
        if args.check:
            print(store.render(time.monotonic()), end="")
            return
        worker.start()
        web.run_app(
            make_app(store), host="127.0.0.1", port=args.port, access_log=None, shutdown_timeout=2
        )
    finally:
        stop.set()
        if worker.is_alive():
            worker.join(timeout=1)
        if not worker.is_alive():
            n.nvmlShutdown()


if __name__ == "__main__":
    main()
