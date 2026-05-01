import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime
import os

from src.config import config

@dataclass
class HeatmapPoint:
    x: float
    y: float
    db_level: float
    noise_type: str
    stress_score: float
    timestamp: datetime

@dataclass
class HeatmapData:
    points: List[HeatmapPoint]
    bounds: Tuple[float, float, float, float]
    resolution: Tuple[int, int]
    timestamp: datetime

class SoundHeatmapGenerator:
    def __init__(self):
        self.resolution = config.visualization.heatmap_resolution
        self.color_map = config.visualization.color_map
        self.db_range = config.visualization.db_range
        
        self.custom_cmap = self._create_custom_colormap()
        
    def _create_custom_colormap(self) -> mcolors.Colormap:
        colors = [
            (0.0, (0.0, 1.0, 0.0)),
            (0.3, (0.5, 1.0, 0.0)),
            (0.5, (1.0, 1.0, 0.0)),
            (0.7, (1.0, 0.5, 0.0)),
            (1.0, (1.0, 0.0, 0.0))
        ]
        
        return mcolors.LinearSegmentedColormap.from_list('noise_heatmap', colors)
    
    def generate_heatmap_data(self, 
                                sensor_data: List[Dict[str, Any]],
                                bounds: Tuple[float, float, float, float],
                                resolution: Optional[Tuple[int, int]] = None) -> HeatmapData:
        if resolution is None:
            resolution = (self.resolution, self.resolution)
        
        min_x, min_y, max_x, max_y = bounds
        width = max_x - min_x
        height = max_y - min_y
        
        points = []
        for data in sensor_data:
            point = HeatmapPoint(
                x=data.get('x', 0),
                y=data.get('y', 0),
                db_level=data.get('db_level', 60),
                noise_type=data.get('noise_type', 'unknown'),
                stress_score=data.get('stress_score', 0.5),
                timestamp=data.get('timestamp', datetime.now())
            )
            points.append(point)
        
        return HeatmapData(
            points=points,
            bounds=bounds,
            resolution=resolution,
            timestamp=datetime.now()
        )
    
    def interpolate_heatmap(self, heatmap_data: HeatmapData) -> np.ndarray:
        min_x, min_y, max_x, max_y = heatmap_data.bounds
        res_x, res_y = heatmap_data.resolution
        
        grid_x = np.linspace(min_x, max_x, res_x)
        grid_y = np.linspace(min_y, max_y, res_y)
        X, Y = np.meshgrid(grid_x, grid_y)
        
        Z = np.zeros_like(X)
        
        if len(heatmap_data.points) == 0:
            return Z
        
        sensor_x = np.array([p.x for p in heatmap_data.points])
        sensor_y = np.array([p.y for p in heatmap_data.points])
        sensor_db = np.array([p.db_level for p in heatmap_data.points])
        
        for i in range(res_y):
            for j in range(res_x):
                distances = np.sqrt((sensor_x - X[i, j])**2 + (sensor_y - Y[i, j])**2)
                
                min_dist = np.min(distances)
                if min_dist < 0.001:
                    closest_idx = np.argmin(distances)
                    Z[i, j] = sensor_db[closest_idx]
                else:
                    weights = 1.0 / (distances**2 + 1e-6)
                    weights = weights / np.sum(weights)
                    Z[i, j] = np.sum(sensor_db * weights)
        
        return Z
    
    def generate_stress_heatmap(self, heatmap_data: HeatmapData) -> np.ndarray:
        min_x, min_y, max_x, max_y = heatmap_data.bounds
        res_x, res_y = heatmap_data.resolution
        
        grid_x = np.linspace(min_x, max_x, res_x)
        grid_y = np.linspace(min_y, max_y, res_y)
        X, Y = np.meshgrid(grid_x, grid_y)
        
        Z = np.zeros_like(X)
        
        if len(heatmap_data.points) == 0:
            return Z
        
        sensor_x = np.array([p.x for p in heatmap_data.points])
        sensor_y = np.array([p.y for p in heatmap_data.points])
        sensor_stress = np.array([p.stress_score for p in heatmap_data.points])
        
        for i in range(res_y):
            for j in range(res_x):
                distances = np.sqrt((sensor_x - X[i, j])**2 + (sensor_y - Y[i, j])**2)
                
                min_dist = np.min(distances)
                if min_dist < 0.001:
                    closest_idx = np.argmin(distances)
                    Z[i, j] = sensor_stress[closest_idx]
                else:
                    weights = 1.0 / (distances**2 + 1e-6)
                    weights = weights / np.sum(weights)
                    Z[i, j] = np.sum(sensor_stress * weights)
        
        return Z
    
    def plot_heatmap(self, 
                       heatmap_data: HeatmapData,
                       title: str = "城市声景热力图",
                       show_stress: bool = False,
                       save_path: Optional[str] = None,
                       show_plot: bool = True) -> Dict[str, Any]:
        fig, axes = plt.subplots(1, 2 if show_stress else 1, figsize=(14 if show_stress else 10, 8))
        if not show_stress:
            axes = [axes]
        
        min_x, min_y, max_x, max_y = heatmap_data.bounds
        
        Z_db = self.interpolate_heatmap(heatmap_data)
        
        im1 = axes[0].imshow(
            Z_db,
            extent=[min_x, max_x, min_y, max_y],
            origin='lower',
            cmap=self.custom_cmap,
            vmin=self.db_range[0],
            vmax=self.db_range[1],
            interpolation='bilinear'
        )
        
        axes[0].set_title(f'{title} - 分贝水平', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('经度/X坐标', fontsize=12)
        axes[0].set_ylabel('纬度/Y坐标', fontsize=12)
        
        cbar1 = plt.colorbar(im1, ax=axes[0])
        cbar1.set_label('分贝 (dB)', fontsize=12)
        cbar1.set_ticks(np.arange(40, 101, 10))
        
        sensor_x = [p.x for p in heatmap_data.points]
        sensor_y = [p.y for p in heatmap_data.points]
        sensor_db = [p.db_level for p in heatmap_data.points]
        
        scatter1 = axes[0].scatter(
            sensor_x, sensor_y,
            c=sensor_db,
            cmap=self.custom_cmap,
            vmin=self.db_range[0],
            vmax=self.db_range[1],
            s=100,
            edgecolors='white',
            linewidths=2,
            zorder=5
        )
        
        for point in heatmap_data.points:
            axes[0].annotate(
                f'{point.db_level:.1f}dB',
                (point.x, point.y),
                xytext=(5, 5),
                textcoords='offset points',
                fontsize=9,
                fontweight='bold',
                color='black',
                bbox=dict(facecolor='white', alpha=0.7, pad=2, edgecolor='none')
            )
        
        if show_stress:
            Z_stress = self.generate_stress_heatmap(heatmap_data)
            
            stress_cmap = plt.cm.get_cmap('RdYlGn_r')
            
            im2 = axes[1].imshow(
                Z_stress,
                extent=[min_x, max_x, min_y, max_y],
                origin='lower',
                cmap=stress_cmap,
                vmin=0,
                vmax=1,
                interpolation='bilinear'
            )
            
            axes[1].set_title(f'{title} - 心理压力指数', fontsize=14, fontweight='bold')
            axes[1].set_xlabel('经度/X坐标', fontsize=12)
            axes[1].set_ylabel('纬度/Y坐标', fontsize=12)
            
            cbar2 = plt.colorbar(im2, ax=axes[1])
            cbar2.set_label('压力指数 (0-1)', fontsize=12)
            cbar2.set_ticks([0, 0.25, 0.5, 0.75, 1.0])
            cbar2.set_ticklabels(['低', '较低', '中等', '较高', '高'])
            
            sensor_stress = [p.stress_score for p in heatmap_data.points]
            scatter2 = axes[1].scatter(
                sensor_x, sensor_y,
                c=sensor_stress,
                cmap=stress_cmap,
                vmin=0,
                vmax=1,
                s=100,
                edgecolors='white',
                linewidths=2,
                zorder=5
            )
            
            for point in heatmap_data.points:
                stress_level = self._get_stress_level(point.stress_score)
                axes[1].annotate(
                    f'{point.stress_score:.2f}\n({stress_level})',
                    (point.x, point.y),
                    xytext=(5, 5),
                    textcoords='offset points',
                    fontsize=8,
                    fontweight='bold',
                    color='black',
                    bbox=dict(facecolor='white', alpha=0.7, pad=2, edgecolor='none')
                )
        
        plt.suptitle(f'{title}\n生成时间: {heatmap_data.timestamp.strftime("%Y-%m-%d %H:%M:%S")}', 
                     fontsize=16, y=1.02)
        plt.tight_layout()
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            plt.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
            print(f"热力图已保存至: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close(fig)
        
        stats = self._calculate_statistics(Z_db, heatmap_data)
        
        return {
            'heatmap_data': Z_db.tolist() if show_stress else None,
            'stress_heatmap_data': Z_stress.tolist() if show_stress else None,
            'statistics': stats,
            'bounds': heatmap_data.bounds,
            'resolution': heatmap_data.resolution,
            'timestamp': heatmap_data.timestamp.isoformat()
        }
    
    def _get_stress_level(self, score: float) -> str:
        if score < 0.3:
            return '低'
        elif score < 0.6:
            return '中'
        else:
            return '高'
    
    def _calculate_statistics(self, Z: np.ndarray, heatmap_data: HeatmapData) -> Dict[str, Any]:
        if Z.size == 0:
            return {}
        
        sensor_dbs = [p.db_level for p in heatmap_data.points]
        
        return {
            'min_db': float(np.min(Z)),
            'max_db': float(np.max(Z)),
            'mean_db': float(np.mean(Z)),
            'median_db': float(np.median(Z)),
            'std_db': float(np.std(Z)),
            'sensor_min': min(sensor_dbs) if sensor_dbs else None,
            'sensor_max': max(sensor_dbs) if sensor_dbs else None,
            'sensor_mean': np.mean(sensor_dbs) if sensor_dbs else None,
            'sensor_count': len(heatmap_data.points),
            'high_noise_areas': {
                'above_75db': float(np.sum(Z >= 75) / Z.size),
                'above_85db': float(np.sum(Z >= 85) / Z.size)
            }
        }
    
    def generate_animated_heatmap(self, 
                                    time_series_data: List[HeatmapData],
                                    title: str = "城市声景动态热力图",
                                    save_path: Optional[str] = None,
                                    interval: int = 500) -> Dict[str, Any]:
        if len(time_series_data) < 2:
            raise ValueError("至少需要两个时间点的数据才能生成动画")
        
        import matplotlib.animation as animation
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        min_x, min_y, max_x, max_y = time_series_data[0].bounds
        
        Z_initial = self.interpolate_heatmap(time_series_data[0])
        
        im = ax.imshow(
            Z_initial,
            extent=[min_x, max_x, min_y, max_y],
            origin='lower',
            cmap=self.custom_cmap,
            vmin=self.db_range[0],
            vmax=self.db_range[1],
            interpolation='bilinear'
        )
        
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('分贝 (dB)', fontsize=12)
        
        title_text = ax.set_title('', fontsize=14, fontweight='bold')
        
        def update(frame):
            data = time_series_data[frame]
            Z = self.interpolate_heatmap(data)
            im.set_array(Z)
            title_text.set_text(
                f'{title}\n时间: {data.timestamp.strftime("%Y-%m-%d %H:%M:%S")}'
            )
            return [im, title_text]
        
        ani = animation.FuncAnimation(
            fig, update,
            frames=len(time_series_data),
            interval=interval,
            blit=True,
            repeat=True
        )
        
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            if save_path.endswith('.gif'):
                ani.save(save_path, writer='pillow', fps=1000/interval)
            else:
                ani.save(save_path, writer='ffmpeg', fps=1000/interval)
            print(f"动态热力图已保存至: {save_path}")
        
        plt.tight_layout()
        plt.show()
        
        return {
            'frames': len(time_series_data),
            'interval_ms': interval,
            'start_time': time_series_data[0].timestamp.isoformat(),
            'end_time': time_series_data[-1].timestamp.isoformat()
        }
    
    def export_heatmap_json(self, 
                              heatmap_data: HeatmapData,
                              save_path: Optional[str] = None) -> Dict[str, Any]:
        Z = self.interpolate_heatmap(heatmap_data)
        
        export_data = {
            'metadata': {
                'timestamp': heatmap_data.timestamp.isoformat(),
                'bounds': list(heatmap_data.bounds),
                'resolution': list(heatmap_data.resolution)
            },
            'sensors': [
                {
                    'x': p.x,
                    'y': p.y,
                    'db_level': p.db_level,
                    'noise_type': p.noise_type,
                    'stress_score': p.stress_score,
                    'timestamp': p.timestamp.isoformat()
                }
                for p in heatmap_data.points
            ],
            'heatmap': Z.tolist(),
            'statistics': self._calculate_statistics(Z, heatmap_data)
        }
        
        if save_path:
            import json
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(export_data, f, indent=2, ensure_ascii=False)
            print(f"热力图JSON已保存至: {save_path}")
        
        return export_data
