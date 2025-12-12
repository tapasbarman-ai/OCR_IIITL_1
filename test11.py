"""
Comprehensive OCR Pipeline Testing Script
Tests your complete PDF-to-text pipeline against ground truth data
Implements all major OCR accuracy metrics: CER, WER, EMR, BLEU, etc.
"""

import os
import sys
import glob
import json
import tempfile
import shutil
from datetime import datetime
import numpy as np
from difflib import SequenceMatcher
import cv2
from PIL import Image
import jiwer

# Import your pipeline function - Update this import path
try:
    from perform_ocr import pdf_to_txt
except ImportError:
    print("Error: Could not import your pipeline function.")
    print("Please update the import statement with your actual module name.")
    sys.exit(1)


class ComprehensiveOCRTester:
    def __init__(self, language='en', use_gpu=True):
        self.language = language
        self.use_gpu = use_gpu
        self.results = []

    def find_paired_files(self, image_folder, text_folder):
        """Find matching image and text files from different folders"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp', '.gif']
        pairs = []

        print(f"Scanning image folder: {image_folder}")
        print(f"Scanning text folder: {text_folder}")

        try:
            # Get all files from both directories
            image_files = [f for f in os.listdir(image_folder)
                           if any(f.lower().endswith(ext) for ext in image_extensions)]
            text_files = [f for f in os.listdir(text_folder) if f.lower().endswith('.txt')]

            print(f"Found {len(image_files)} image files")
            print(f"Found {len(text_files)} text files")

            # Find matching pairs
            for image_file in image_files:
                base_name = os.path.splitext(image_file)[0]
                corresponding_text = f"{base_name}.txt"

                if corresponding_text in text_files:
                    image_path = os.path.join(image_folder, image_file)
                    text_path = os.path.join(text_folder, corresponding_text)
                    pairs.append((image_path, text_path))

        except Exception as e:
            print(f"Error scanning directories: {e}")
            return []

        print(f"Found {len(pairs)} matching image-text pairs")
        return pairs

    def create_temp_pdf_from_image(self, image_path):
        """Create a temporary PDF from image since your pipeline expects PDF input"""
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as temp_pdf:
                img = Image.open(image_path)

                # Convert to RGB if necessary
                if img.mode != 'RGB':
                    img = img.convert('RGB')

                # Save as PDF with high quality
                img.save(temp_pdf.name, 'PDF', resolution=300.0, quality=95)
                return temp_pdf.name

        except Exception as e:
            print(f"Error creating PDF from {image_path}: {e}")
            return None

    def preprocess_text(self, text):
        """Clean and normalize text for comparison"""
        if not text:
            return ""
        return ' '.join(text.split()).strip()

    def calculate_cer(self, predicted_text, ground_truth_text):
        """Calculate Character Error Rate (CER) using Levenshtein distance"""
        pred_clean = self.preprocess_text(predicted_text).lower()
        gt_clean = self.preprocess_text(ground_truth_text).lower()

        if len(gt_clean) == 0:
            return 1.0 if len(pred_clean) > 0 else 0.0

        # Calculate Levenshtein distance
        distance = self.levenshtein_distance(pred_clean, gt_clean)
        cer = distance / len(gt_clean)
        return cer

    def calculate_wer(self, predicted_text, ground_truth_text):
        """Calculate Word Error Rate (WER)"""
        try:
            pred_clean = self.preprocess_text(predicted_text)
            gt_clean = self.preprocess_text(ground_truth_text)

            wer = jiwer.wer(gt_clean, pred_clean)
            return wer
        except:
            # Fallback method if jiwer fails
            pred_words = self.preprocess_text(predicted_text).split()
            gt_words = self.preprocess_text(ground_truth_text).split()

            if len(gt_words) == 0:
                return 1.0 if len(pred_words) > 0 else 0.0

            distance = self.word_levenshtein_distance(pred_words, gt_words)
            return distance / len(gt_words)

    def levenshtein_distance(self, s1, s2):
        """Calculate Levenshtein distance between two strings"""
        if len(s1) < len(s2):
            return self.levenshtein_distance(s2, s1)

        if len(s2) == 0:
            return len(s1)

        previous_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]

    def word_levenshtein_distance(self, words1, words2):
        """Calculate word-level Levenshtein distance"""
        if len(words1) < len(words2):
            return self.word_levenshtein_distance(words2, words1)

        if len(words2) == 0:
            return len(words1)

        previous_row = list(range(len(words2) + 1))
        for i, w1 in enumerate(words1):
            current_row = [i + 1]
            for j, w2 in enumerate(words2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (w1 != w2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row

        return previous_row[-1]

    def calculate_bleu_score(self, predicted_text, ground_truth_text):
        """Calculate BLEU score for text similarity"""
        try:
            from nltk.translate.bleu_score import sentence_bleu
            predicted_tokens = self.preprocess_text(predicted_text).split()
            ground_truth_tokens = self.preprocess_text(ground_truth_text).split()

            if len(ground_truth_tokens) == 0:
                return 0.0

            return sentence_bleu([ground_truth_tokens], predicted_tokens)
        except ImportError:
            print("NLTK not available. Install with: pip install nltk")
            return None
        except:
            return 0.0

    def calculate_exact_match_rate(self, predicted_text, ground_truth_text):
        """Calculate Exact Match Rate (EMR)"""
        pred_clean = self.preprocess_text(predicted_text).lower()
        gt_clean = self.preprocess_text(ground_truth_text).lower()
        return 1.0 if pred_clean == gt_clean else 0.0

    def calculate_comprehensive_metrics(self, predicted_text, ground_truth_text):
        """Calculate all OCR accuracy metrics"""
        pred_clean = self.preprocess_text(predicted_text)
        gt_clean = self.preprocess_text(ground_truth_text)

        # Character-level metrics
        char_accuracy = SequenceMatcher(None, pred_clean.lower(), gt_clean.lower()).ratio()
        cer = self.calculate_cer(predicted_text, ground_truth_text)

        # Word-level metrics
        wer = self.calculate_wer(predicted_text, ground_truth_text)
        word_accuracy = 1.0 - wer if wer <= 1.0 else 0.0

        # Other metrics
        bleu_score = self.calculate_bleu_score(predicted_text, ground_truth_text)
        exact_match = self.calculate_exact_match_rate(predicted_text, ground_truth_text)

        # Length-based metrics
        length_ratio = len(pred_clean) / len(gt_clean) if len(gt_clean) > 0 else 0.0
        word_count_ratio = len(pred_clean.split()) / len(gt_clean.split()) if len(gt_clean.split()) > 0 else 0.0

        return {
            'character_accuracy': char_accuracy,
            'character_error_rate': cer,
            'word_accuracy': word_accuracy,
            'word_error_rate': wer,
            'bleu_score': bleu_score,
            'exact_match_rate': exact_match,
            'length_ratio': length_ratio,
            'word_count_ratio': word_count_ratio,
            'predicted_length': len(pred_clean),
            'ground_truth_length': len(gt_clean),
            'predicted_word_count': len(pred_clean.split()),
            'ground_truth_word_count': len(gt_clean.split())
        }

    def extract_text_from_pipeline_output(self, output_directory):
        """Extract text from your pipeline's output files"""
        try:
            # Look for text files in the Inds directory
            inds_folder = os.path.join(output_directory, "Inds")

            if not os.path.exists(inds_folder):
                print(f"Warning: Inds folder not found in {output_directory}")
                return "Pipeline output not found"

            # Get all .txt files from Inds folder
            txt_files = glob.glob(os.path.join(inds_folder, "*.txt"))

            if not txt_files:
                print(f"Warning: No .txt files found in {inds_folder}")
                return "No text files generated"

            # Combine all text files (in case of multi-page documents)
            combined_text = []
            for txt_file in sorted(txt_files):
                with open(txt_file, 'r', encoding='utf-8') as f:
                    content = f.read().strip()
                    if content:
                        combined_text.append(content)

            return '\n'.join(combined_text)

        except Exception as e:
            print(f"Error extracting text from pipeline output: {e}")
            return "Error extracting pipeline output"

    def validate_image_quality(self, image_path):
        """Validate image quality for OCR"""
        try:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            height, width = img.shape

            quality_issues = []

            # Check resolution
            if height < 300 or width < 300:
                quality_issues.append(f"Low resolution: {width}x{height}")

            # Check contrast
            contrast = img.std()
            if contrast < 30:
                quality_issues.append(f"Low contrast: {contrast:.2f}")

            # Check brightness
            brightness = img.mean()
            if brightness < 50 or brightness > 200:
                quality_issues.append(f"Poor brightness: {brightness:.2f}")

            return len(quality_issues) == 0, quality_issues

        except Exception as e:
            return False, [f"Error analyzing image: {e}"]

    def test_single_pair(self, image_path, text_path, temp_dir):
        """Test a single image-text pair"""
        base_name = os.path.splitext(os.path.basename(image_path))[0]
        print(f"\nTesting: {base_name}")

        try:
            # Validate image quality
            is_quality_ok, quality_issues = self.validate_image_quality(image_path)
            if not is_quality_ok:
                print(f"Image quality warnings: {'; '.join(quality_issues)}")

            # Load ground truth
            with open(text_path, 'r', encoding='utf-8') as f:
                ground_truth = f.read()

            # Create temporary PDF from image
            temp_pdf = self.create_temp_pdf_from_image(image_path)
            if not temp_pdf:
                return None

            try:
                # Create unique output folder for this test
                output_folder_name = f"test_output_{base_name}"

                # Run your pipeline
                print(f"Running pipeline on {base_name}...")

                output_directory = pdf_to_txt(
                    orig_pdf_path=temp_pdf,
                    project_folder_name=output_folder_name,
                    lang=self.language,
                    enable_tables=True,
                    enable_equations=False,
                    enable_figures=False
                )

                # Extract predicted text from pipeline output
                predicted_text = self.extract_text_from_pipeline_output(output_directory)

                # Calculate comprehensive metrics
                metrics = self.calculate_comprehensive_metrics(predicted_text, ground_truth)

                result = {
                    'image_file': os.path.basename(image_path),
                    'text_file': os.path.basename(text_path),
                    'predicted_text': predicted_text,
                    'ground_truth': ground_truth,
                    'metrics': metrics,
                    'quality_issues': quality_issues,
                    'output_directory': output_directory
                }

                # Print key results
                print(
                    f"Character Accuracy: {metrics['character_accuracy']:.3f} ({metrics['character_accuracy'] * 100:.1f}%)")
                print(f"CER: {metrics['character_error_rate']:.3f}")
                print(f"Word Accuracy: {metrics['word_accuracy']:.3f} ({metrics['word_accuracy'] * 100:.1f}%)")
                print(f"WER: {metrics['word_error_rate']:.3f}")

                return result

            finally:
                # Clean up temporary PDF
                if os.path.exists(temp_pdf):
                    os.unlink(temp_pdf)

        except Exception as e:
            print(f"Error processing {base_name}: {e}")
            return None

    def test_folders(self, image_folder, text_folder, output_report_path=None, cleanup_output=True):
        """Test all paired files from two different folders"""
        print("=" * 80)
        print("COMPREHENSIVE OCR PIPELINE PERFORMANCE TESTING")
        print("=" * 80)

        # Find paired files
        pairs = self.find_paired_files(image_folder, text_folder)

        if not pairs:
            print("No matching pairs found. Exiting.")
            return []

        # Create temporary directory for processing
        with tempfile.TemporaryDirectory() as temp_dir:
            results = []

            for i, (image_path, text_path) in enumerate(pairs, 1):
                print(f"\nProgress: {i}/{len(pairs)}")

                result = self.test_single_pair(image_path, text_path, temp_dir)
                if result:
                    results.append(result)

                    # Optional: Clean up pipeline output to save disk space
                    if cleanup_output and 'output_directory' in result:
                        try:
                            shutil.rmtree(result['output_directory'])
                            del result['output_directory']
                        except Exception as e:
                            print(f"Warning: Could not clean up {result['output_directory']}: {e}")

        # Calculate overall statistics
        if results:
            self.calculate_overall_stats(results)

            # Save detailed report
            if output_report_path:
                self.save_detailed_report(results, output_report_path, image_folder, text_folder)

        return results

    def calculate_overall_stats(self, results):
        """Calculate and print overall statistics"""
        if not results:
            return

        metrics_keys = [
            'character_accuracy', 'character_error_rate', 'word_accuracy',
            'word_error_rate', 'bleu_score', 'exact_match_rate', 'length_ratio'
        ]

        print("\n" + "=" * 80)
        print("COMPREHENSIVE PERFORMANCE SUMMARY")
        print("=" * 80)

        print(f"Total files tested: {len(results)}")

        for metric in metrics_keys:
            values = []
            for r in results:
                if metric in r['metrics'] and r['metrics'][metric] is not None:
                    values.append(r['metrics'][metric])

            if values:
                mean_val = np.mean(values)
                std_val = np.std(values)
                min_val = np.min(values)
                max_val = np.max(values)

                print(f"\n{metric.replace('_', ' ').title()}:")
                if 'error_rate' in metric:
                    print(f"  Mean: {mean_val:.3f} ({mean_val * 100:.1f}% error)")
                    print(f"  Best: {min_val:.3f} ({min_val * 100:.1f}% error)")
                    print(f"  Worst: {max_val:.3f} ({max_val * 100:.1f}% error)")
                else:
                    print(f"  Mean: {mean_val:.3f} ({mean_val * 100:.1f}%)")
                    print(f"  Best: {max_val:.3f} ({max_val * 100:.1f}%)")
                    print(f"  Worst: {min_val:.3f} ({min_val * 100:.1f}%)")
                print(f"  Std Dev: {std_val:.3f}")

        # Show best and worst performing files
        char_acc_results = [(r['image_file'], r['metrics']['character_accuracy']) for r in results]
        char_acc_results.sort(key=lambda x: x[1])

        print(f"\nWorst Performing Files (Character Accuracy):")
        for filename, acc in char_acc_results[:5]:
            print(f"  {filename}: {acc:.3f} ({acc * 100:.1f}%)")

        print(f"\nBest Performing Files (Character Accuracy):")
        for filename, acc in char_acc_results[-5:]:
            print(f"  {filename}: {acc:.3f} ({acc * 100:.1f}%)")

        # Performance benchmarking
        excellent_files = sum(1 for _, acc in char_acc_results if acc >= 0.95)
        good_files = sum(1 for _, acc in char_acc_results if 0.85 <= acc < 0.95)
        fair_files = sum(1 for _, acc in char_acc_results if 0.70 <= acc < 0.85)
        poor_files = sum(1 for _, acc in char_acc_results if acc < 0.70)

        print(f"\nPerformance Distribution:")
        print(f"  Excellent (≥95%): {excellent_files} files ({excellent_files / len(results) * 100:.1f}%)")
        print(f"  Good (85-94%): {good_files} files ({good_files / len(results) * 100:.1f}%)")
        print(f"  Fair (70-84%): {fair_files} files ({fair_files / len(results) * 100:.1f}%)")
        print(f"  Poor (<70%): {poor_files} files ({poor_files / len(results) * 100:.1f}%)")

    def save_detailed_report(self, results, output_path, image_folder, text_folder):
        """Save detailed results to JSON file"""
        # Create output directory if it doesn't exist
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        report = {
            'test_info': {
                'timestamp': datetime.now().isoformat(),
                'image_folder': image_folder,
                'text_folder': text_folder,
                'language': self.language,
                'total_files': len(results)
            },
            'summary_statistics': self.get_summary_stats(results),
            'detailed_results': []
        }

        for result in results:
            detailed_result = {
                'image_file': result['image_file'],
                'text_file': result['text_file'],
                'metrics': result['metrics'],
                'quality_issues': result.get('quality_issues', []),
                'predicted_text_preview': result['predicted_text'][:200] + "..." if len(
                    result['predicted_text']) > 200 else result['predicted_text'],
                'ground_truth_preview': result['ground_truth'][:200] + "..." if len(result['ground_truth']) > 200 else
                result['ground_truth']
            }
            report['detailed_results'].append(detailed_result)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)

        print(f"\nDetailed report saved to: {output_path}")

    def get_summary_stats(self, results):
        """Get summary statistics for the report"""
        if not results:
            return {}

        metrics_keys = [
            'character_accuracy', 'character_error_rate', 'word_accuracy',
            'word_error_rate', 'bleu_score', 'exact_match_rate'
        ]
        summary = {}

        for metric in metrics_keys:
            values = []
            for r in results:
                if metric in r['metrics'] and r['metrics'][metric] is not None:
                    values.append(r['metrics'][metric])

            if values:
                summary[metric] = {
                    'mean': float(np.mean(values)),
                    'std': float(np.std(values)),
                    'min': float(np.min(values)),
                    'max': float(np.max(values)),
                    'count': len(values)
                }

        return summary


def main():
    """Main function for command-line usage"""
    if len(sys.argv) != 4:
        print("Usage: python comprehensive_ocr_test.py <image_folder> <text_folder> <language>")
        print("Example: python comprehensive_ocr_test.py /path/to/images /path/to/texts en")
        print("\nSupported languages: en, hi, ta, bn, te, kn, mr, ur, etc.")
        sys.exit(1)

    image_folder = sys.argv[1]
    text_folder = sys.argv[2]
    language = sys.argv[3]

    if not os.path.exists(image_folder):
        print(f"Error: Image folder '{image_folder}' does not exist")
        sys.exit(1)

    if not os.path.exists(text_folder):
        print(f"Error: Text folder '{text_folder}' does not exist")
        sys.exit(1)

    # Create reports directory
    reports_dir = "reports"
    os.makedirs(reports_dir, exist_ok=True)

    # Initialize tester
    tester = ComprehensiveOCRTester(language=language, use_gpu=True)

    # Run comprehensive tests
    report_filename = f'comprehensive_ocr_report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json'
    report_path = os.path.join(reports_dir, report_filename)

    results = tester.test_folders(
        image_folder=image_folder,
        text_folder=text_folder,
        output_report_path=report_path,
        cleanup_output=True  # Set to False if you want to keep pipeline outputs for inspection
    )

    print(f"\n" + "=" * 80)
    print(f"TESTING COMPLETED!")
    print(f"Processed {len(results)} files successfully.")
    print(f"Detailed report saved to: {report_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
