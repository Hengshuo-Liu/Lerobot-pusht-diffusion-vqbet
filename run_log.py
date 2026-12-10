# run_log.py - run a command, show its output as usual, and also save all output to a log file.
# Usage: python run_log.py logs\vqbet.txt lerobot-train --policy.type=vqbet ...
import os
import shutil
import subprocess
import sys


def main():
    if len(sys.argv) < 3:
        print("Usage: python run_log.py LOG_FILE COMMAND [ARGS ...]")
        return 1
    log_path, cmd = sys.argv[1], sys.argv[2:]
    exe = shutil.which(cmd[0])
    if exe is None:
        print(f"Command not found: {cmd[0]} (did you run 'conda activate lerobot'?)")
        return 1
    cmd[0] = exe
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)

    # unbuffered output, and UTF-8 so the log file has no broken characters
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    out = sys.stdout.buffer
    with open(log_path, "ab") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
        try:
            while True:
                chunk = proc.stdout.read1(65536)
                if not chunk:
                    break
                out.write(chunk)
                out.flush()
                log.write(chunk)
                log.flush()
        except KeyboardInterrupt:
            proc.terminate()
        code = proc.wait()
    print(f"\n[run_log] finished, exit code {code}. Log file: {log_path}")
    return code


if __name__ == "__main__":
    sys.exit(main())