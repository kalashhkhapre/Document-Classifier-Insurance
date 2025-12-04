"""
Benchmark Classification Performance

Tests classification speed, accuracy, and component performance
on sample documents.
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import logging
import time
from typing import List, Dict, Any
from datetime import datetime

from src.utils.logger import configure_app_logging, get_logger
from src.models.model_loader import load_config, check_gpu_availability
from src.classification.ensemble import ensemble_classify
from src.classification.embedding_classifier import load_category_index
from src.utils.metrics import format_time, to_percentage

# Configure logging
configure_app_logging(logging.INFO)
logger = get_logger(__name__)


# Sample test texts for each category
SAMPLE_DOCUMENTS = {
    "Claim Form": """
        INSURANCE CLAIM FORM
        Claim Number: CLM-2024-12345
        Policy Number: POL-987654
        Claimant Name: John Smith
        Date of Loss: December 1, 2024
        Incident Description: Vehicle collision on Highway 101
        Damage Details: Front bumper damage, headlight broken
        Estimated Loss: $3,500
    """,
    
    "Invoice": """
        INVOICE
        Invoice Number: INV-2024-56789
        Date: December 3, 2024
        Bill To: ABC Insurance Company
        Items:
        1. Vehicle repair services - $2,500
        2. Parts replacement - $800
        3. Labor charges - $200
        Total Amount Due: $3,500
        Payment Terms: Net 30 days
    """,
    
    "Policy Document": """
        INSURANCE POLICY
        Policy Number: POL-123456
        Policyholder: Jane Doe
        Effective Date: January 1, 2024
        Expiration Date: December 31, 2024
        Coverage: Comprehensive Auto Insurance
        Premium: $1,200 annually
        Deductible: $500
        Terms and Conditions: This policy covers damages to the insured vehicle
        including collision, comprehensive, and liability coverage.
        Exclusions: Intentional damage, racing, commercial use
    """,
    
    "Inspection Report": """
        PROPERTY INSPECTION REPORT
        Inspection Date: December 2, 2024
        Inspector Name: Mike Johnson
        Property Address: 123 Main Street
        Inspection Type: Pre-purchase home inspection
        Findings:
        - Roof condition: Good, estimated 10 years remaining
        - Foundation: Minor cracks noted, no structural concerns
        - Electrical system: Up to code
        - Plumbing: Some age-related wear, functional
        Overall Assessment: Property is in good condition with minor maintenance items
    """,
    
    "Correspondence": """
        Dear Mr. Smith,
        
        RE: Policy Renewal Notice - Policy #POL-987654
        
        Thank you for being a valued customer of ABC Insurance Company.
        
        This letter is to inform you that your auto insurance policy is due for
        renewal on January 1, 2025. We are pleased to offer you continued coverage
        with updated terms.
        
        Please review the enclosed renewal documents and contact us if you have
        any questions.
        
        Sincerely,
        Customer Service Department
        ABC Insurance Company
    """
}


def run_single_benchmark(
    text: str,
    expected_label: str,
    labels: List[str],
    zero_shot_model: str,
    embedding_model: str,
    use_gpu: bool
) -> Dict[str, Any]:
    """Run benchmark on a single document."""
    
    start_time = time.time()
    
    try:
        result = ensemble_classify(
            text=text,
            labels=labels,
            zero_shot_model=zero_shot_model,
            embedding_model=embedding_model,
            use_gpu=use_gpu,
            categories_path="config/categories.yaml"
        )
        
        duration = time.time() - start_time
        
        is_correct = result.label == expected_label
        
        return {
            "expected": expected_label,
            "predicted": result.label,
            "confidence": result.confidence,
            "duration": duration,
            "correct": is_correct,
            "zero_shot_label": result.zero_shot_label,
            "zero_shot_score": result.zero_shot_score,
            "embedding_label": result.embedding_label,
            "embedding_score": result.embedding_score,
            "heuristic_label": result.heuristic_label,
            "heuristic_score": result.heuristic_score,
        }
    
    except Exception as e:
        logger.error(f"Benchmark failed for {expected_label}: {str(e)}")
        return {
            "expected": expected_label,
            "predicted": "ERROR",
            "confidence": 0.0,
            "duration": time.time() - start_time,
            "correct": False,
            "error": str(e)
        }


def display_result(category: str, result: Dict[str, Any]):
    """Display individual benchmark result."""
    
    status = "✅" if result["correct"] else "❌"
    
    logger.info(f"{status} {category}")
    logger.info(f"   Expected: {result['expected']}")
    logger.info(f"   Predicted: {result['predicted']}")
    logger.info(f"   Confidence: {to_percentage(result['confidence'])}%")
    logger.info(f"   Duration: {format_time(result['duration'])}")
    
    if result.get("zero_shot_label"):
        logger.info(f"   Zero-Shot: {result['zero_shot_label']} ({to_percentage(result['zero_shot_score'])}%)")
    if result.get("embedding_label"):
        logger.info(f"   Embedding: {result['embedding_label']} ({to_percentage(result['embedding_score'])}%)")
    if result.get("heuristic_label"):
        logger.info(f"   Heuristic: {result['heuristic_label']} ({to_percentage(result['heuristic_score'])}%)")
    
    logger.info("")


def calculate_statistics(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate aggregate statistics."""
    
    correct_count = sum(1 for r in results if r["correct"])
    total_count = len(results)
    accuracy = correct_count / total_count if total_count > 0 else 0
    
    durations = [r["duration"] for r in results]
    avg_duration = sum(durations) / len(durations) if durations else 0
    
    confidences = [r["confidence"] for r in results if r["correct"]]
    avg_confidence = sum(confidences) / len(confidences) if confidences else 0
    
    stats = {
        "total": total_count,
        "correct": correct_count,
        "incorrect": total_count - correct_count,
        "accuracy": accuracy,
        "avg_duration": avg_duration,
        "min_duration": min(durations) if durations else 0,
        "max_duration": max(durations) if durations else 0,
        "avg_confidence": avg_confidence,
    }
    
    return stats


def display_statistics(stats: Dict[str, Any]):
    """Display benchmark statistics."""
    
    logger.info("=" * 70)
    logger.info("BENCHMARK STATISTICS")
    logger.info("=" * 70)
    logger.info(f"Total documents: {stats['total']}")
    logger.info(f"Correct predictions: {stats['correct']}")
    logger.info(f"Incorrect predictions: {stats['incorrect']}")
    logger.info(f"Accuracy: {to_percentage(stats['accuracy'])}%")
    logger.info("")
    logger.info(f"Average duration: {format_time(stats['avg_duration'])}")
    logger.info(f"Min duration: {format_time(stats['min_duration'])}")
    logger.info(f"Max duration: {format_time(stats['max_duration'])}")
    logger.info("")
    logger.info(f"Average confidence (correct): {to_percentage(stats['avg_confidence'])}%")
    logger.info("=" * 70)


def main():
    """Run benchmark tests."""
    
    logger.info("=" * 70)
    logger.info("CLASSIFICATION BENCHMARK")
    logger.info("=" * 70)
    logger.info(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    logger.info("")
    
    try:
        # Check GPU
        gpu_info = check_gpu_availability()
        if gpu_info["cuda_available"]:
            logger.info(f"✅ Using GPU: {gpu_info['devices'][0]['name']}")
        else:
            logger.info("ℹ️  Using CPU")
        logger.info("")
        
        # Load configuration
        logger.info("Loading configuration...")
        config = load_config("config/config.yaml")
        
        classification_config = config.get("classification", {})
        labels = classification_config.get("labels", [])
        zero_shot_model = classification_config.get("zero_shot_model")
        embedding_model = classification_config.get("embedding_model")
        use_gpu = classification_config.get("use_gpu", False)
        
        logger.info(f"Categories: {', '.join(labels)}")
        logger.info("")
        
        # Load FAISS index
        logger.info("Loading FAISS index...")
        index_path = Path("data/embeddings/category_vectors.index")
        mapping_path = Path("data/embeddings/id_to_label.yaml")
        
        if not index_path.exists() or not mapping_path.exists():
            logger.error("FAISS index not found. Run: python scripts/generate_embeddings.py")
            return 1
        
        load_category_index(index_path, mapping_path)
        logger.info("✅ Index loaded")
        logger.info("")
        
        # Run benchmarks
        logger.info("=" * 70)
        logger.info("RUNNING BENCHMARKS")
        logger.info("=" * 70)
        logger.info("")
        
        results = []
        
        for category, text in SAMPLE_DOCUMENTS.items():
            logger.info(f"Testing: {category}...")
            
            result = run_single_benchmark(
                text=text,
                expected_label=category,
                labels=labels,
                zero_shot_model=zero_shot_model,
                embedding_model=embedding_model,
                use_gpu=use_gpu
            )
            
            results.append(result)
            display_result(category, result)
        
        # Display statistics
        stats = calculate_statistics(results)
        display_statistics(stats)
        
        # Save results
        logger.info("")
        logger.info("Saving results...")
        
        import json
        results_dir = Path("data/output")
        results_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_file = results_dir / f"benchmark_{timestamp}.json"
        
        benchmark_data = {
            "timestamp": datetime.now().isoformat(),
            "config": {
                "zero_shot_model": zero_shot_model,
                "embedding_model": embedding_model,
                "use_gpu": use_gpu,
            },
            "results": results,
            "statistics": stats
        }
        
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(benchmark_data, f, indent=2)
        
        logger.info(f"✅ Results saved to: {results_file}")
        logger.info("")
        
        return 0
    
    except Exception as e:
        logger.error(f"Benchmark failed: {str(e)}")
        logger.exception("Full traceback:")
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
