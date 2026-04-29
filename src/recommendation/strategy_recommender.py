import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum

class StrategyCategory(Enum):
    TRAFFIC_MANAGEMENT = "traffic_management"
    GREEN_INFRASTRUCTURE = "green_infrastructure"
    SOUND_MASKING = "sound_masking"
    URBAN_PLANNING = "urban_planning"
    TIME_BASED = "time_based"

@dataclass
class InterventionStrategy:
    strategy_id: str
    category: StrategyCategory
    name: str
    description: str
    expected_impact: float
    implementation_cost: str
    time_to_implement: str
    priority: int
    target_noise_types: List[str]
    target_time_periods: List[str]
    spatial_requirements: Dict[str, Any]
    prerequisites: List[str]
    metrics_for_success: List[str]

@dataclass
class RecommendationResult:
    location: Tuple[float, float]
    timestamp: datetime
    current_noise_profile: Dict[str, Any]
    predicted_noise_profile: Dict[str, Any]
    primary_strategies: List[InterventionStrategy]
    secondary_strategies: List[InterventionStrategy]
    quick_wins: List[InterventionStrategy]
    long_term_recommendations: List[InterventionStrategy]
    impact_analysis: Dict[str, Any]
    confidence_score: float

class StrategyDatabase:
    def __init__(self):
        self.strategies: Dict[str, InterventionStrategy] = {}
        self._initialize_default_strategies()
    
    def _initialize_default_strategies(self):
        self.add_strategy(InterventionStrategy(
            strategy_id="TM_001",
            category=StrategyCategory.TRAFFIC_MANAGEMENT,
            name="动态交通信号灯调整",
            description="根据实时噪音水平动态调整交通信号灯节奏，减少车辆怠速和加速噪音",
            expected_impact=0.25,
            implementation_cost="中等",
            time_to_implement="1-2周",
            priority=1,
            target_noise_types=["traffic", "siren"],
            target_time_periods=["morning_peak", "evening_peak"],
            spatial_requirements={"type": "intersection", "min_width": 20},
            prerequisites=["智能交通信号灯系统", "噪音监测设备"],
            metrics_for_success=["怠速时间减少", "平均车速稳定", "峰值噪音降低"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="TM_002",
            category=StrategyCategory.TRAFFIC_MANAGEMENT,
            name="分时段限行措施",
            description="在噪音敏感区域实施分时段重型车辆限行，减少高噪音车辆通行",
            expected_impact=0.4,
            implementation_cost="高",
            time_to_implement="2-4周",
            priority=2,
            target_noise_types=["traffic", "construction"],
            target_time_periods=["night", "morning_early"],
            spatial_requirements={"type": "residential", "proximity_to_school": True},
            prerequisites=["交通监控系统", "公众沟通渠道"],
            metrics_for_success=["重型车流量减少", "夜间噪音降低", "投诉数量减少"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="GI_001",
            category=StrategyCategory.GREEN_INFRASTRUCTURE,
            name="声屏障绿植带布局",
            description="在噪音源与敏感区域之间种植多层绿植隔离带，形成自然声屏障",
            expected_impact=0.35,
            implementation_cost="高",
            time_to_implement="3-6个月",
            priority=3,
            target_noise_types=["traffic", "construction"],
            target_time_periods=["all"],
            spatial_requirements={"type": "corridor", "min_width": 5, "min_length": 50},
            prerequisites=["园林设计", "土地使用权"],
            metrics_for_success=["噪音衰减率", "绿植覆盖率", "居民满意度"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="GI_002",
            category=StrategyCategory.GREEN_INFRASTRUCTURE,
            name="垂直绿化墙",
            description="在建筑物立面安装垂直绿化系统，增强噪音吸收能力",
            expected_impact=0.2,
            implementation_cost="中等",
            time_to_implement="1-2个月",
            priority=4,
            target_noise_types=["traffic", "crowd"],
            target_time_periods=["all"],
            spatial_requirements={"type": "building_facade", "min_height": 3},
            prerequisites=["结构评估", "灌溉系统"],
            metrics_for_success=["墙面覆盖率", "室内噪音降低", "热岛效应缓解"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="SM_001",
            category=StrategyCategory.SOUND_MASKING,
            name="掩蔽性白噪音系统",
            description="在公园、步行街等区域安装智能白噪音播放系统，用自然声景掩蔽干扰噪音",
            expected_impact=0.3,
            implementation_cost="中等",
            time_to_implement="1-2周",
            priority=1,
            target_noise_types=["traffic", "crowd", "construction"],
            target_time_periods=["daytime", "evening"],
            spatial_requirements={"type": "public_space", "power_access": True},
            prerequisites=["电力设施", "声学测量"],
            metrics_for_success=["感知舒适度提升", "停留时间增加", "投诉减少"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="SM_002",
            category=StrategyCategory.SOUND_MASKING,
            name="动态声音景观",
            description="根据实时噪音类型播放相应的掩蔽声音（如流水声、鸟鸣声）",
            expected_impact=0.25,
            implementation_cost="高",
            time_to_implement="2-4周",
            priority=2,
            target_noise_types=["all"],
            target_time_periods=["all"],
            spatial_requirements={"type": "public_space", "wifi_access": True},
            prerequisites=["智能音响系统", "噪音识别AI"],
            metrics_for_success=["匹配准确率", "用户反馈评分", "压力指数降低"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="UP_001",
            category=StrategyCategory.URBAN_PLANNING,
            name="噪音分区规划",
            description="根据声环境质量重新划定城市功能分区，确保噪音源与敏感区域隔离",
            expected_impact=0.5,
            implementation_cost="极高",
            time_to_implement="6-12个月",
            priority=5,
            target_noise_types=["all"],
            target_time_periods=["all"],
            spatial_requirements={"type": "city_level", "planning_authority": True},
            prerequisites=["城市规划审批", "公众参与"],
            metrics_for_success=["功能区隔离度", "整体噪音水平", "长期投诉趋势"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="UP_002",
            category=StrategyCategory.URBAN_PLANNING,
            name="步行友好型街道设计",
            description="重新设计街道空间，减少车辆空间，增加步行和绿化区域，创造安静的城市环境",
            expected_impact=0.45,
            implementation_cost="高",
            time_to_implement="3-6个月",
            priority=4,
            target_noise_types=["traffic", "crowd"],
            target_time_periods=["all"],
            spatial_requirements={"type": "street", "min_width": 15},
            prerequisites=["市政工程审批", "交通影响评估"],
            metrics_for_success=["车流量变化", "步行交通增加", "噪音水平变化"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="TB_001",
            category=StrategyCategory.TIME_BASED,
            name="分时段施工管制",
            description="限制高噪音施工活动在敏感时段（夜间、午休）进行",
            expected_impact=0.35,
            implementation_cost="低",
            time_to_implement="1-3天",
            priority=1,
            target_noise_types=["construction"],
            target_time_periods=["night", "noon_rest"],
            spatial_requirements={"type": "construction_zone"},
            prerequisites=["施工许可管理", "执法监督"],
            metrics_for_success=["违规施工次数", "夜间投诉减少", "施工噪音限制"]
        ))
        
        self.add_strategy(InterventionStrategy(
            strategy_id="TB_002",
            category=StrategyCategory.TIME_BASED,
            name="弹性工作时间引导",
            description="通过政策引导企业实行弹性工作制，分散通勤高峰，减少交通噪音",
            expected_impact=0.2,
            implementation_cost="中等",
            time_to_implement="1-2个月",
            priority=3,
            target_noise_types=["traffic"],
            target_time_periods=["morning_peak", "evening_peak"],
            spatial_requirements={"type": "business_district"},
            prerequisites=["企业合作", "政策宣传"],
            metrics_for_success=["高峰流量分散度", "通勤时间变化", "噪音峰值降低"]
        ))
    
    def add_strategy(self, strategy: InterventionStrategy):
        self.strategies[strategy.strategy_id] = strategy
    
    def get_strategies_by_category(self, category: StrategyCategory) -> List[InterventionStrategy]:
        return [s for s in self.strategies.values() if s.category == category]
    
    def get_strategies_by_noise_type(self, noise_type: str) -> List[InterventionStrategy]:
        return [s for s in self.strategies.values() 
                if noise_type in s.target_noise_types or "all" in s.target_noise_types]
    
    def get_strategies_by_priority(self, max_priority: int = 3) -> List[InterventionStrategy]:
        return [s for s in self.strategies.values() if s.priority <= max_priority]

class StrategyRecommender:
    def __init__(self):
        self.strategy_db = StrategyDatabase()
        self.recommendation_history: List[RecommendationResult] = []
    
    def recommend(self, 
                  current_noise: Dict[str, Any],
                  predicted_noise: Dict[str, Any],
                  location: Tuple[float, float],
                  area_type: str = 'commercial') -> RecommendationResult:
        timestamp = datetime.now()
        
        dominant_noise_type = self._identify_dominant_noise(current_noise)
        noise_severity = self._assess_severity(current_noise)
        time_sensitivity = self._assess_time_sensitivity(timestamp)
        
        candidate_strategies = self._filter_candidates(
            dominant_noise_type, noise_severity, time_sensitivity, area_type
        )
        
        scored_strategies = self._score_strategies(
            candidate_strategies, current_noise, predicted_noise, area_type
        )
        
        sorted_strategies = sorted(scored_strategies, key=lambda x: x[1], reverse=True)
        
        primary, secondary, quick_wins, long_term = self._categorize_strategies(
            [s[0] for s in sorted_strategies]
        )
        
        impact_analysis = self._calculate_impact_analysis(
            primary + secondary, current_noise
        )
        
        confidence_score = self._calculate_confidence(current_noise, predicted_noise)
        
        result = RecommendationResult(
            location=location,
            timestamp=timestamp,
            current_noise_profile=current_noise,
            predicted_noise_profile=predicted_noise,
            primary_strategies=primary,
            secondary_strategies=secondary,
            quick_wins=quick_wins,
            long_term_recommendations=long_term,
            impact_analysis=impact_analysis,
            confidence_score=confidence_score
        )
        
        self.recommendation_history.append(result)
        return result
    
    def _identify_dominant_noise(self, noise_profile: Dict[str, Any]) -> str:
        noise_types = noise_profile.get('noise_types', {})
        if noise_types:
            return max(noise_types.items(), key=lambda x: x[1])[0]
        return noise_profile.get('dominant_type', 'traffic')
    
    def _assess_severity(self, noise_profile: Dict[str, Any]) -> str:
        db_level = noise_profile.get('db_level', 60)
        if db_level >= 85:
            return 'critical'
        elif db_level >= 75:
            return 'high'
        elif db_level >= 65:
            return 'medium'
        else:
            return 'low'
    
    def _assess_time_sensitivity(self, timestamp: datetime) -> str:
        hour = timestamp.hour
        if 22 <= hour or hour < 6:
            return 'critical'
        elif 12 <= hour < 14:
            return 'high'
        elif (7 <= hour < 9) or (17 <= hour < 19):
            return 'medium'
        else:
            return 'low'
    
    def _filter_candidates(self, dominant_noise: str, severity: str,
                            time_sensitivity: str, area_type: str) -> List[InterventionStrategy]:
        candidates = self.strategy_db.get_strategies_by_noise_type(dominant_noise)
        
        if severity in ['critical', 'high']:
            candidates = [s for s in candidates if s.priority <= 3]
        
        if time_sensitivity in ['critical', 'high']:
            candidates = [s for s in candidates 
                        if any(t in s.target_time_periods 
                              for t in ['night', 'noon_rest', 'morning_peak', 'evening_peak'])]
        
        return candidates
    
    def _score_strategies(self, strategies: List[InterventionStrategy],
                          current_noise: Dict[str, Any],
                          predicted_noise: Dict[str, Any],
                          area_type: str) -> List[Tuple[InterventionStrategy, float]]:
        scored = []
        
        for strategy in strategies:
            score = 0.0
            
            priority_weight = {1: 1.0, 2: 0.8, 3: 0.6, 4: 0.4, 5: 0.2}
            score += priority_weight.get(strategy.priority, 0.3) * 0.3
            
            score += strategy.expected_impact * 0.3
            
            cost_weight = {'低': 1.0, '中等': 0.7, '高': 0.4, '极高': 0.2}
            score += cost_weight.get(strategy.implementation_cost, 0.3) * 0.2
            
            time_weight = {
                '1-3天': 1.0, '1-2周': 0.8, '2-4周': 0.6,
                '1-2个月': 0.4, '3-6个月': 0.3, '6-12个月': 0.1
            }
            score += time_weight.get(strategy.time_to_implement, 0.2) * 0.2
            
            scored.append((strategy, min(1.0, score)))
        
        return scored
    
    def _categorize_strategies(self, strategies: List[InterventionStrategy]):
        primary = []
        secondary = []
        quick_wins = []
        long_term = []
        
        for strategy in strategies:
            if strategy.priority <= 2:
                primary.append(strategy)
            else:
                secondary.append(strategy)
            
            if strategy.implementation_cost in ['低', '中等'] and strategy.time_to_implement in ['1-3天', '1-2周']:
                quick_wins.append(strategy)
            
            if strategy.time_to_implement in ['3-6个月', '6-12个月']:
                long_term.append(strategy)
        
        return primary, secondary, quick_wins, long_term
    
    def _calculate_impact_analysis(self, strategies: List[InterventionStrategy],
                                    current_noise: Dict[str, Any]) -> Dict[str, Any]:
        if not strategies:
            return {'expected_reduction': 0, 'strategies_applied': 0}
        
        max_impact = max(s.expected_impact for s in strategies)
        avg_impact = sum(s.expected_impact for s in strategies) / len(strategies)
        
        current_db = current_noise.get('db_level', 70)
        expected_db_reduction = current_db * max_impact
        
        cost_summary = {}
        for s in strategies:
            cost = s.implementation_cost
            cost_summary[cost] = cost_summary.get(cost, 0) + 1
        
        category_summary = {}
        for s in strategies:
            cat = s.category.value
            category_summary[cat] = category_summary.get(cat, 0) + 1
        
        return {
            'current_db': current_db,
            'expected_reduction_db': expected_db_reduction,
            'expected_final_db': current_db - expected_db_reduction,
            'max_impact_factor': max_impact,
            'average_impact_factor': avg_impact,
            'cost_distribution': cost_summary,
            'category_distribution': category_summary,
            'strategies_count': len(strategies)
        }
    
    def _calculate_confidence(self, current_noise: Dict[str, Any],
                               predicted_noise: Dict[str, Any]) -> float:
        confidence = 0.5
        
        if current_noise.get('db_level', 0) > 0:
            confidence += 0.1
        
        if predicted_noise:
            confidence += 0.1
        
        noise_types = current_noise.get('noise_types', {})
        if noise_types:
            max_prob = max(noise_types.values()) if noise_types else 0
            if max_prob > 0.7:
                confidence += 0.2
            elif max_prob > 0.5:
                confidence += 0.1
        
        return min(0.95, max(0.3, confidence))
    
    def get_recommendation_summary(self, result: RecommendationResult) -> Dict[str, Any]:
        return {
            'location': result.location,
            'timestamp': result.timestamp.isoformat(),
            'current_noise': result.current_noise_profile,
            'primary_strategies_count': len(result.primary_strategies),
            'secondary_strategies_count': len(result.secondary_strategies),
            'quick_wins_count': len(result.quick_wins),
            'long_term_count': len(result.long_term_recommendations),
            'impact_analysis': result.impact_analysis,
            'confidence': result.confidence_score
        }
