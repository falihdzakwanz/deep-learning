# ============================================================================
# EKSPERIMEN LENGKAP: PLAIN-34 vs RESNET-34
# Master script untuk menjalankan kedua tahap eksperimen secara berurutan
# ============================================================================

import os
import sys
import time
import subprocess
from datetime import datetime


def print_header(title):
    """Print formatted header"""
    print("\\n" + "=" * 80)
    print(title.center(80))
    print("=" * 80)


def print_step(step_num, title, description):
    """Print formatted step"""
    print(f"\\n🔹 LANGKAH {step_num}: {title}")
    print("-" * 60)
    print(description)
    print("-" * 60)


def check_prerequisites():
    """Check if all required files exist"""
    print_step(
        0, "CHECKING PREREQUISITES", "Memastikan semua file yang dibutuhkan tersedia"
    )

    required_files = [
        "plain34.py",
        "resnet34.py",
        "train_plain34.py",
        "train_resnet34.py",
        "analyze_experiments.py",
        "train.csv",
    ]

    missing_files = []
    for file in required_files:
        if not os.path.exists(file):
            missing_files.append(file)
        else:
            print(f"✅ {file} - Found")

    if missing_files:
        print(f"\\n❌ MISSING FILES:")
        for file in missing_files:
            print(f"   - {file}")
        print(
            "\\nPlease ensure all required files are present before running the experiment."
        )
        return False

    print("\\n✅ All prerequisite files found!")
    return True


def run_experiment_stage(script_name, stage_name, stage_description):
    """Run a single experiment stage"""
    print(f"\\n🚀 Starting {stage_name}...")
    print(f"📋 Description: {stage_description}")

    start_time = time.time()

    try:
        # Run the training script
        result = subprocess.run(
            [sys.executable, script_name], capture_output=False, text=True, check=True
        )

        end_time = time.time()
        duration = end_time - start_time

        print(f"\\n✅ {stage_name} completed successfully!")
        print(f"⏱️ Duration: {duration/60:.1f} minutes")

        return True

    except subprocess.CalledProcessError as e:
        print(f"\\n❌ {stage_name} failed with error code {e.returncode}")
        print("Please check the error messages above and resolve any issues.")
        return False
    except KeyboardInterrupt:
        print(f"\\n🛑 {stage_name} interrupted by user")
        return False
    except Exception as e:
        print(f"\\n❌ {stage_name} failed with unexpected error: {e}")
        return False


def main():
    print_header("EKSPERIMEN PLAIN-34 vs RESNET-34")

    print("📚 TUJUAN EKSPERIMEN:")
    print("   1. Menganalisis performa Plain-34 (tanpa residual connections)")
    print("   2. Menganalisis performa ResNet-34 (dengan residual connections)")
    print(
        "   3. Membandingkan kedua model untuk membuktikan efektivitas residual connections"
    )
    print("   4. Memahami degradation problem dan solusinya")

    print("\\n⚙️ KONFIGURASI EKSPERIMEN:")
    print(
        "   - Dataset: 5 Makanan Indonesia (nasi goreng, rendang, soto ayam, bakso, gado-gado)"
    )
    print("   - Architecture: ResNet-34 depth (34 layers)")
    print("   - Hyperparameters: Identical untuk kedua model (fair comparison)")
    print("   - Training: 50 epochs with early stopping jika diperlukan")

    print("\\n📝 TAHAPAN EKSPERIMEN:")
    print("   Tahap 1: Train Plain-34 (baseline)")
    print("   Tahap 2: Train ResNet-34 (with residual connections)")
    print("   Tahap 3: Comprehensive analysis dan comparison")

    # Get user confirmation
    response = input("\\n❓ Apakah Anda ingin memulai eksperimen lengkap? (y/N): ")
    if response.lower() not in ["y", "yes"]:
        print("Eksperimen dibatalkan.")
        return

    print("\\n🎬 MEMULAI EKSPERIMEN LENGKAP...")

    # Check prerequisites
    if not check_prerequisites():
        return

    # Record experiment start time
    experiment_start_time = time.time()

    # TAHAP 1: Plain-34 Training
    print_step(
        1,
        "TRAINING PLAIN-34 BASELINE",
        "Melatih model Plain-34 tanpa residual connections untuk baseline performance",
    )

    stage1_success = run_experiment_stage(
        "train_plain34.py",
        "Plain-34 Training",
        "Training ResNet-34 architecture without skip connections",
    )

    if not stage1_success:
        print("\\n🛑 Eksperimen dihentikan karena Tahap 1 gagal")
        return

    # TAHAP 2: ResNet-34 Training
    print_step(
        2,
        "TRAINING RESNET-34",
        "Melatih model ResNet-34 dengan residual connections menggunakan hyperparameters identik",
    )

    stage2_success = run_experiment_stage(
        "train_resnet34.py",
        "ResNet-34 Training",
        "Training ResNet-34 architecture with residual connections",
    )

    if not stage2_success:
        print("\\n🛑 Eksperimen dihentikan karena Tahap 2 gagal")
        print("⚠️ Plain-34 results masih tersedia untuk analisis parsial")
        return

    # TAHAP 3: Comprehensive Analysis
    print_step(
        3,
        "COMPREHENSIVE ANALYSIS",
        "Membuat analisis lengkap dan perbandingan kedua model",
    )

    stage3_success = run_experiment_stage(
        "analyze_experiments.py",
        "Comprehensive Analysis",
        "Detailed comparison and analysis of both models",
    )

    if not stage3_success:
        print("\\n⚠️ Analisis gagal, tetapi hasil training tersedia")
        print("Anda dapat menjalankan analyze_experiments.py secara manual")

    # Calculate total experiment time
    total_time = time.time() - experiment_start_time

    # Final Summary
    print_header("EKSPERIMEN SELESAI")

    print(
        f"⏱️ Total waktu eksperimen: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)"
    )
    print(f"📅 Selesai pada: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    print("\\n📁 FILES YANG DIHASILKAN:")
    generated_files = [
        "plain34_best.pth - Best Plain-34 model weights",
        "plain34_final.pth - Final Plain-34 model weights",
        "plain-34_results.json - Plain-34 detailed results",
        "plain34_training_history.png - Plain-34 training plots",
        "resnet34_best.pth - Best ResNet-34 model weights",
        "resnet34_final.pth - Final ResNet-34 model weights",
        "resnet-34_results.json - ResNet-34 detailed results",
        "resnet34_training_history.png - ResNet-34 training plots",
        "plain34_vs_resnet34_comparison.png - Side-by-side comparison",
        "comprehensive_analysis_plain34_vs_resnet34.png - Comprehensive analysis plots",
        "experimental_analysis_report.txt - Detailed written report",
    ]

    for i, file in enumerate(generated_files, 1):
        print(f"   {i:2d}. {file}")

    print("\\n🎯 HASIL EKSPERIMEN:")

    # Try to load and display key results
    try:
        import json

        # Load results
        with open("plain-34_results.json", "r") as f:
            plain_results = json.load(f)

        with open("resnet-34_results.json", "r") as f:
            resnet_results = json.load(f)

        # Display key metrics
        plain_best = plain_results["best_validation_accuracy"]
        resnet_best = resnet_results["best_validation_accuracy"]
        improvement = resnet_best - plain_best

        print(f"   📊 Plain-34 Best Validation Accuracy:  {plain_best:.2f}%")
        print(f"   📊 ResNet-34 Best Validation Accuracy: {resnet_best:.2f}%")
        print(f"   📈 Improvement dengan Residual Connections: {improvement:+.2f}%")

        if improvement > 5:
            print(
                "   🎉 KESIMPULAN: Residual connections memberikan peningkatan signifikan!"
            )
        elif improvement > 2:
            print(
                "   ✅ KESIMPULAN: Residual connections memberikan peningkatan yang meaningful"
            )
        elif improvement > 0:
            print(
                "   📈 KESIMPULAN: Residual connections memberikan peningkatan modest"
            )
        else:
            print(
                "   ❓ KESIMPULAN: Manfaat residual connections tidak jelas untuk task ini"
            )

    except FileNotFoundError:
        print("   ⚠️ Result files tidak ditemukan untuk summary otomatis")
        print("   📄 Silakan lihat file individual untuk hasil detail")
    except Exception as e:
        print(f"   ⚠️ Error loading results: {e}")

    print("\\n📚 PENGGUNAAN HASIL:")
    print("   1. Baca experimental_analysis_report.txt untuk analisis lengkap")
    print("   2. Lihat plot comparison untuk visualisasi perbandingan")
    print("   3. Gunakan model weights (.pth files) untuk inference")
    print("   4. Rujuk JSON files untuk data numerik detail")

    print("\\n🎓 PEMBELAJARAN KUNCI:")
    print("   - Memahami degradation problem pada deep networks")
    print("   - Efektivitas residual connections sebagai solusi")
    print("   - Pentingnya fair comparison dalam eksperimen ML")
    print("   - Metodologi eksperimen yang sistematis dan reproducible")

    print("\\n✨ EKSPERIMEN BERHASIL DISELESAIKAN! ✨")


if __name__ == "__main__":
    main()
