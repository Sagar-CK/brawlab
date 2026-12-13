"""Build a private copy of our offline recorder with two actions per observation."""
import hashlib
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[2]
MOD = REPO / "data/game-mod"
RECORDER = MOD / "work-benchmark/BrawlLabRecorder.as"
TEMPLATE = MOD / "arena-apps/BrawlhallaConfirm1.app/Contents/Resources/BrawlhallaAir.swf"


def one(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected recorder version at {old!r}")
    return source.replace(old, new)


def build(out):
    if hashlib.sha256(RECORDER.read_bytes()).hexdigest() != "fd04164d511ad9e898d8be696df913ae527f4f677874dc8f73fa7dc7c71554fa":
        raise ValueError("Recorder source changed")
    if hashlib.sha256(TEMPLATE.read_bytes()).hexdigest() != "5510b92e86ab45cb387c279b6952c54476d64a3cdadefe1c9e0343b39daa1e87":
        raise ValueError("Private arena template changed")
    text = RECORDER.read_text()
    text = one(text, "private static var pMask:uint = 0;", "private static var pMask:uint = 0;\n      private static var twoPolicies:Boolean = false;")
    text = one(text, "var pc:* = apCfg != null ? apCfg.policy : null;", "var pc:* = apCfg != null ? apCfg.policy : null;\n         twoPolicies = pc != null && pc.two_policies === true && mIds.length == 2;")
    text = one(text, "return m & 0x3FFF;", "return twoPolicies ? (m & 0xFFFFF) : (m & 0x3FFF);")
    text = one(text, "if(rIn != null)\n                     {", "if(rIn != null || twoPolicies)\n                     {")
    old = "rk >= 0 && rk < rTicks ? readMask(rk,rj) : 0"
    text = one(text, old, "twoPolicies ? (rj == pIdx ? (pMask & 1023) : ((pMask >>> 10) & 1023)) : (" + old + ")")
    text = one(text, '"policy":(pIdx >= 0 ?', '"self_play":twoPolicies,"policy":(pIdx >= 0 ?')
    out.mkdir(parents=True, exist_ok=True)
    source = out / "BrawlLabRecorder.as"
    host = out / "CustomQueueingEvent.as"
    source.write_text(text)
    subprocess.run([sys.executable, str(MOD / "scripts/build_host_class.py"), str(source), str(host)], check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["java", "-XX:ActiveProcessorCount=2", "-Xmx2g", "-jar", str(MOD / "tools/ffdec/ffdec-cli.jar"),
                    "-air", "-replace", str(TEMPLATE), str(out / "selfplay.swf"), "CustomQueueingEvent", str(host)], check=True)
    print(hashlib.sha256((out / "selfplay.swf").read_bytes()).hexdigest())


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
