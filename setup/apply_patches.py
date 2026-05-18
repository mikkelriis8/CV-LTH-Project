#!/usr/bin/env python3
import os
import shutil

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    
    source_base = os.path.join(script_dir, "modified_files")
    target_base = os.path.join(project_root, "prune_voc")
    
    if not os.path.exists(source_base):
        print(f"Error: Source directory '{source_base}' not found.")
        return

    print("Starting Project Environment Setup...")
    
    patched_count = 0

    for root, _, files in os.walk(source_base):
        for file in files:
            src_file_path = os.path.join(root, file)

            rel_path = os.path.relpath(src_file_path, source_base)

            dst_file_path = os.path.join(target_base, rel_path)
            dst_dir = os.path.dirname(dst_file_path)

            os.makedirs(dst_dir, exist_ok=True)

            if os.path.exists(dst_file_path) and not os.path.exists(dst_file_path + ".bak"):
                shutil.copy2(dst_file_path, dst_file_path + ".bak")
                print(f"  [Backup] Saved original: prune_voc/{rel_path}.bak")

            shutil.copy2(src_file_path, dst_file_path)
            print(f"  [Patched] Injected modifications into: prune_voc/{rel_path}")
            patched_count += 1

    print(f"Setup complete! Successfully applied {patched_count} file patch(es).")

if __name__ == "__main__":
    main()