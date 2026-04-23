import subprocess
import sys

def run_command(command):
    try:
        subprocess.run(command, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed executing: {command}\n{e}")
        sys.exit(1)

def main():
    print("[INFO] Cleaning up old containers...")
    subprocess.run("docker-compose down", shell=True, capture_output=True)

    print("[INFO] Starting Docker Compose (detached)...")
    run_command("docker-compose up -d")

    print("[INFO] Attaching to container session...")

    print("[INFO] Docker container is running. To leave the session, type 'exit'")
    
    subprocess.run("docker exec -it lth-run /bin/bash", shell=True)

    stop = input("Stop container and free resources? (y/n): ").lower()
    if stop == 'y':
        run_command("docker-compose down")
        print("[INFO] Environment stopped.")

if __name__ == "__main__":
    main()