"""
model_benchmarking.py
Performance benchmarking and optimization for all ML components.
Includes latency measurement, memory profiling, and optimization techniques.
"""
import torch
import time
import psutil
import numpy as np
from collections import defaultdict
import json
from pathlib import Path
import matplotlib.pyplot as plt


class ModelBenchmark:
    """Benchmark ML models for performance metrics."""
    
    def __init__(self, output_dir="benchmarks"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.results = defaultdict(list)
        
    def benchmark_inference_time(self, model, input_data, num_runs=100, warmup=10):
        """Measure inference latency."""
        model.eval()
        device = next(model.parameters()).device
        
        # Warmup
        with torch.no_grad():
            for _ in range(warmup):
                if isinstance(input_data, tuple):
                    _ = model(*[x.to(device) if torch.is_tensor(x) else x for x in input_data])
                else:
                    _ = model(input_data.to(device) if torch.is_tensor(input_data) else input_data)
        
        # Benchmark
        times = []
        with torch.no_grad():
            for _ in range(num_runs):
                start = time.perf_counter()
                if isinstance(input_data, tuple):
                    _ = model(*[x.to(device) if torch.is_tensor(x) else x for x in input_data])
                else:
                    _ = model(input_data.to(device) if torch.is_tensor(input_data) else input_data)
                end = time.perf_counter()
                times.append((end - start) * 1000)  # Convert to ms
                
        return {
            'mean_ms': np.mean(times),
            'std_ms': np.std(times),
            'median_ms': np.median(times),
            'min_ms': np.min(times),
            'max_ms': np.max(times),
            'p95_ms': np.percentile(times, 95),
            'p99_ms': np.percentile(times, 99)
        }
        
    def benchmark_memory_usage(self, model, input_data):
        """Measure GPU/CPU memory usage."""
        device = next(model.parameters()).device
        
        if device.type == '_cuda':
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
            
        model.eval()
        with torch.no_grad():
            if isinstance(input_data, tuple):
                _ = model(*[x.to(device) if torch.is_tensor(x) else x for x in input_data])
            else:
                _ = model(input_data.to(device) if torch.is_tensor(input_data) else input_data)
                
        memory_stats = {}
        if device.type == 'cuda':
            memory_stats['gpu_memory_mb'] = torch.cuda.max_memory_allocated() / (1024 ** 2)
            memory_stats['gpu_memory_reserved_mb'] = torch.cuda.memory_reserved() / (1024 ** 2)
        else:
            process = psutil.Process()
            memory_stats['cpu_memory_mb'] = process.memory_info().rss / (1024 ** 2)
            
        return memory_stats
        
    def benchmark_model_size(self, model):
        """Measure model size in MB."""
        param_size = 0
        buffer_size = 0
        
        for param in model.parameters():
            param_size += param.nelement() * param.element_size()
            
        for buffer in model.buffers():
            buffer_size += buffer.nelement() * buffer.element_size()
            
        total_size_mb = (param_size + buffer_size) / (1024 ** 2)
        param_size_mb = param_size / (1024 ** 2)
        
        return {
            'total_size_mb': total_size_mb,
            'param_size_mb': param_size_mb,
            'num_parameters': sum(p.numel() for p in model.parameters())
        }
        
    def run_full_benchmark(self, model_name, model, input_data):
        """Run complete benchmark suite."""
        print(f"Benchmarking {model_name}...")
        
        # Model size
        size_stats = self.benchmark_model_size(model)
        print(f"  Model size: {size_stats['total_size_mb']:.2f} MB ({size_stats['num_parameters']:,} parameters)")
        
        # Inference time
        time_stats = self.benchmark_inference_time(model, input_data)
        print(f"  Inference time: {time_stats['mean_ms']:.2f}ms (±{time_stats['std_ms']:.2f}ms)")
        
        # Memory usage
        memory_stats = self.benchmark_memory_usage(model, input_data)
        if 'gpu_memory_mb' in memory_stats:
            print(f"  GPU memory: {memory_stats['gpu_memory_mb']:.2f} MB")
        else:
            print(f"  CPU memory: {memory_stats['cpu_memory_mb']:.2f} MB")
            
        # Combine results
        results = {
            'model_name': model_name,
            'size_stats': size_stats,
            'time_stats': time_stats,
            'memory_stats': memory_stats
        }
        
        self.results[model_name] = results
        return results
        
    def save_results(self, filename="benchmark_results.json"):
        """Save benchmark results to JSON."""
        with open(self.output_dir / filename, 'w') as f:
            json.dump(self.results, f, indent=2)
            
    def plot_results(self):
        """Plot benchmark results comparison."""
        if not self.results:
            print("No benchmark results to plot.")
            return
            
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        model_names = list(self.results.keys())
        
        # Inference time comparison
        times = [self.results[name]['time_stats']['mean_ms'] for name in model_names]
        axes[0, 0].bar(model_names, times)
        axes[0, 0].set_title('Inference Time (ms)')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # Model size comparison
        sizes = [self.results[name]['size_stats']['total_size_mb'] for name in model_names]
        axes[0, 1].bar(model_names, sizes)
        axes[0, 1].set_title('Model Size (MB)')
        axes[0, 1].tick_params(axis='x', rotation=45)
        
        # Parameter count comparison
        params = [self.results[name]['size_stats']['num_parameters'] for name in model_names]
        axes[1, 0].bar(model_names, params)
        axes[1, 0].set_title('Number of Parameters')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # Memory usage comparison
        memory_values = []
        for name in model_names:
            mem_stats = self.results[name]['memory_stats']
            if 'gpu_memory_mb' in mem_stats:
                memory_values.append(mem_stats['gpu_memory_mb'])
            else:
                memory_values.append(mem_stats.get('cpu_memory_mb', 0))
        axes[1, 1].bar(model_names, memory_values)
        axes[1, 1].set_title('Memory Usage (MB)')
        axes[1, 1].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'benchmark_comparison.png')
        plt.show()


class ModelOptimizer:
    """Optimize models for production deployment."""
    
    @staticmethod
    def quantize_model(model, calibration_data=None):
        """Apply quantization to reduce model size and improve inference speed."""
        print("Applying model quantization...")
        
        # Dynamic quantization for CPU
        quantized_model = torch.quantization.quantize_dynamic(
            model,
            {torch.nn.Linear, torch.nn.Conv2d},
            dtype=torch.qint8
        )
        
        return quantized_model
        
    @staticmethod
    def prune_model(model, pruning_ratio=0.2):
        """Apply magnitude pruning to reduce model size."""
        print(f"Applying model pruning (ratio: {pruning_ratio})...")
        
        import torch.nn.utils.prune as prune
        
        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear):
                parameters_to_prune.append((module, 'weight'))
                
        # Apply global pruning
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=pruning_ratio
        )
        
        return model
        
    @staticmethod
    def compile_model(model, example_input):
        """Use torch.compile for optimization (PyTorch 2.0+)"""
        print("Applying torch.compile optimization...")
        
        try:
            compiled_model = torch.compile(model)
            return compiled_model
        except Exception as e:
            print(f"torch.compile not available: {e}")
            return model
            
    @staticmethod
    def optimize_for_mobile(model):
        """Optimize model for mobile deployment."""
        print("Optimizing for mobile deployment...")
        
        # Convert to mobile format
        scripted_model = torch.jit.script(model)
        
        return scripted_model
        
    @staticmethod
    def benchmark_optimization(original_model, optimized_model, input_data, num_runs=50):
        """Compare performance before and after optimization."""
        benchmark = ModelBenchmark()
        
        print("Benchmarking original model...")
        original_results = benchmark.benchmark_inference_time(original_model, input_data, num_runs)
        
        print("Benchmarking optimized model...")
        optimized_results = benchmark.benchmark_inference_time(optimized_model, input_data, num_runs)
        
        speedup = original_results['mean_ms'] / optimized_results['mean_ms']
        
        print(f"\nOptimization Results:")
        print(f"  Original: {original_results['mean_ms']:.2f}ms")
        print(f"  Optimized: {optimized_results['mean_ms']:.2f}ms")
        print(f"  Speedup: {speedup:.2f}x")
        
        return {
            'original': original_results,
            'optimized': optimized_results,
            'speedup': speedup
        }


class RealTimeProfiler:
    """Profile real-time performance during application runtime."""
    
    def __init__(self, window_size=100):
        self.window_size = window_size
        self.metrics = defaultdict(list)
        
    def record_inference(self, model_name, inference_time_ms):
        """Record inference time for a specific model."""
        self.metrics[f"{model_name}_inference"].append(inference_time_ms)
        
        # Keep only recent measurements
        if len(self.metrics[f"{model_name}_inference"]) > self.window_size:
            self.metrics[f"{model_name}_inference"].pop(0)
            
    def record_fps(self, fps):
        """Record application FPS."""
        self.metrics["fps"].append(fps)
        if len(self.metrics["fps"]) > self.window_size:
            self.metrics["fps"].pop(0)
            
    def get_current_stats(self):
        """Get current performance statistics."""
        stats = {}
        
        for key, values in self.metrics.items():
            if values:
                stats[key] = {
                    'mean': np.mean(values),
                    'std': np.std(values),
                    'min': np.min(values),
                    'max': np.max(values),
                    'current': values[-1]
                }
                
        return stats
        
    def print_stats(self):
        """Print current performance statistics."""
        stats = self.get_current_stats()
        
        print("\n=== Real-time Performance Stats ===")
        for key, value in stats.items():
            print(f"{key}: {value['current']:.2f} (avg: {value['mean']:.2f})")
            
    def is_performance_acceptable(self, target_fps=30, max_inference_ms=50):
        """Check if performance meets targets."""
        stats = self.get_current_stats()
        
        fps_acceptable = stats.get("fps", {}).get("mean", 0) >= target_fps
        
        inference_acceptable = True
        for key, value in stats.items():
            if "inference" in key and value.get("mean", 0) > max_inference_ms:
                inference_acceptable = False
                break
                
        return fps_acceptable and inference_acceptable


def run_benchmark_suite():
    """Run comprehensive benchmark suite on all models."""
    print("Starting comprehensive benchmark suite...")
    
    benchmark = ModelBenchmark()
    optimizer = ModelOptimizer()
    
    # This would be called with actual models in production
    # Example usage:
    # from ml_gesture_classifier import GestureLSTM
    # from sketch_diffusion import SketchDiffusionModel
    # from neural_style_transfer import TransformerNetwork
    # from drawing_transformer import DrawingTransformer
    
    # gesture_model = GestureLSTM().to('cuda')
    # gesture_input = torch.randn(1, 30, 42).to('cuda')
    # benchmark.run_full_benchmark("Gesture LSTM", gesture_model, gesture_input)
    
    # diffusion_model = SketchDiffusionModel().to('cuda')
    # diffusion_input = (torch.randn(1, 3, 256, 256).to('cuda'), 
    #                    torch.tensor([[100.0]]).to('cuda'),
    #                    torch.randn(1, 1, 256, 256).to('cuda'))
    # benchmark.run_full_benchmark("Sketch Diffusion", diffusion_model, diffusion_input)
    
    # Save and plot results
    benchmark.save_results()
    benchmark.plot_results()
    
    print("Benchmark suite completed!")


if __name__ == "__main__":
    run_benchmark_suite()
