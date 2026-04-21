import subprocess
import os
import sys

def run_command(command):
    """Executes a shell command and prints output."""
    try:
        subprocess.run(command, shell=True, check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error executing: {command}\n{e}")
        sys.exit(1)

def main():
    print("=" * 50)
    print("🚀 LTH-ObjectRecognition Environment Starter")
    print("=" * 50)

    # 1. Clean up any existing containers
    print("🧹 Cleaning up old containers...")
    subprocess.run("docker-compose down", shell=True, capture_output=True)

    # 2. Start the container
    print("📦 Starting Docker Compose (detached)...")
    run_command("docker-compose up -d")

    # 3. Enter the container interactively
    print("💻 Attaching to container session...")
    print("-" * 50)
    print("QUICK SETUP HINT:")
    print("  cd prune_voc/lib")
    print("  TORCH_CUDA_ARCH_LIST=\"8.0\" pip install -e .")
    print("-" * 50)
    
    # Drops directly into the bash prompt
    subprocess.run("docker exec -it lth-run /bin/bash", shell=True)

    # 4. Cleanup on exit
    stop = input("\n🛑 Stop container and free resources? (y/n): ").lower()
    if stop == 'y':
        run_command("docker-compose down")
        print("✅ Environment stopped.")

if __name__ == "__main__":
    main()