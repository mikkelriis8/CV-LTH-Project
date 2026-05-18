import subprocess
import sys

def run_command(command):
    try:
        subprocess.run(command, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"[ERROR] Failed executing: {command}\n{e}")
        sys.exit(1)

def main():
    instance = input("Instance name (e.g. exp1): ").strip()

    if not instance:
        print("[ERROR] Instance name required")
        sys.exit(1)

    print(f"[INFO] Starting instance '{instance}'...")

    run_command(f"docker compose -p {instance} up -d")

    print("[INFO] Attaching to container...")
    
    print("[INFO] Docker container is running. To leave the session, type 'exit'")

    container_name = f"{instance}-lth-1"

    subprocess.run(
        f"docker exec -it {container_name} /bin/bash",
        shell=True
    )

    print(f"[INFO] Stopping instance '{instance}'...")

    run_command(f"docker compose -p {instance} down")

    print("[INFO] Environment stopped.")

if __name__ == "__main__":
    main()