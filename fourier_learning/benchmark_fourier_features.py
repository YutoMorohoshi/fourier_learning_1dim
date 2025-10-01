#!/usr/bin/env python3
"""
Fourier feature計算のベンチマークスクリプト
各最適化版の性能を比較します
"""

import time
import subprocess
import sys
import os


def run_benchmark(script_name, description):
    """ベンチマークを実行"""
    print(f"\n{'='*60}")
    print(f"ベンチマーク実行: {description}")
    print(f"スクリプト: {script_name}")
    print(f"{'='*60}")

    start_time = time.time()

    try:
        result = subprocess.run(
            [sys.executable, script_name],
            capture_output=True,
            text=True,
            timeout=3600,  # 1時間のタイムアウト
        )

        end_time = time.time()
        elapsed_time = end_time - start_time

        if result.returncode == 0:
            print(f"✅ 成功: {elapsed_time:.2f}秒")
            return elapsed_time
        else:
            print(f"❌ エラー: {result.stderr}")
            return None

    except subprocess.TimeoutExpired:
        print("⏰ タイムアウト（1時間）")
        return None
    except Exception as e:
        print(f"❌ 例外: {e}")
        return None


def main():
    """メイン関数"""
    print("Fourier Feature計算のベンチマーク")
    print("=" * 60)

    # ベンチマーク対象のスクリプト
    benchmarks = [
        ("fourier_feature_exact2.py", "元のコード（並列処理あり）"),
        ("fourier_feature_exact2_optimized.py", "最適化版1（キャッシュ + バッチ処理）"),
        (
            "fourier_feature_exact2_ultra_optimized.py",
            "最適化版2（固有値分解 + サンプル並列）",
        ),
    ]

    results = {}

    for script_name, description in benchmarks:
        if os.path.exists(script_name):
            elapsed_time = run_benchmark(script_name, description)
            if elapsed_time is not None:
                results[description] = elapsed_time
        else:
            print(f"⚠️  ファイルが見つかりません: {script_name}")

    # 結果の比較
    print(f"\n{'='*60}")
    print("ベンチマーク結果")
    print(f"{'='*60}")

    if results:
        # 元のコードの実行時間を基準として比較
        baseline = None
        for desc, time_val in results.items():
            if "元のコード" in desc:
                baseline = time_val
                break

        for description, elapsed_time in results.items():
            if baseline and "元のコード" not in description:
                speedup = baseline / elapsed_time
                print(f"{description}: {elapsed_time:.2f}秒 (速度向上: {speedup:.2f}x)")
            else:
                print(f"{description}: {elapsed_time:.2f}秒")

        if baseline:
            print(f"\n最速のコード: {min(results, key=results.get)}")
            print(f"最遅のコード: {max(results, key=results.get)}")
    else:
        print("ベンチマーク結果がありません")


if __name__ == "__main__":
    main()

