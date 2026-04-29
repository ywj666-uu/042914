"""
情绪关联分析系统
抓取本地社交媒体情绪，将市民主观投诉与客观数据关联
精准定位"隐性噪音"痛点
"""

import numpy as np
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import json
import math
import re
from collections import deque

from src.core.settings import get_settings
from src.core.errors import DataException, ErrorCode
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle


class SentimentType(Enum):
    POSITIVE = "positive"
    NEUTRAL = "neutral"
    NEGATIVE = "negative"
    ANGRY = "angry"
    STRESSED = "stressed"
    FRUSTRATED = "frustrated"


class ComplaintCategory(Enum):
    TRAFFIC = "traffic"
    CONSTRUCTION = "construction"
    CROWD = "crowd"
    COMMERCIAL = "commercial"
    INDUSTRY = "industry"
    NEIGHBOR = "neighbor"
    TRANSPORT = "transport"
    UNKNOWN = "unknown"


class PriorityLevel(Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass
class SocialMediaPost:
    post_id: str
    platform: str
    user_id: str
    
    content: str
    timestamp: datetime
    
    location: Optional[Tuple[float, float]] = None
    location_name: Optional[str] = None
    
    sentiment: str = SentimentType.NEUTRAL.value
    sentiment_score: float = 0.0
    
    complaint_category: Optional[str] = None
    is_noise_complaint: bool = False
    
    keywords: List[str] = field(default_factory=list)
    entities: List[str] = field(default_factory=list)
    
    likes: int = 0
    shares: int = 0
    comments: int = 0
    
    urgency_score: float = 0.0
    priority: str = PriorityLevel.LOW.value
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "post_id": self.post_id,
            "platform": self.platform,
            "content_preview": self.content[:100] + "..." if len(self.content) > 100 else self.content,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "location": list(self.location) if self.location else None,
            "location_name": self.location_name,
            "sentiment": self.sentiment,
            "sentiment_score": self.sentiment_score,
            "complaint_category": self.complaint_category,
            "is_noise_complaint": self.is_noise_complaint,
            "keywords": self.keywords,
            "likes": self.likes,
            "shares": self.shares,
            "comments": self.comments,
            "urgency_score": self.urgency_score,
            "priority": self.priority
        }


@dataclass
class NoiseComplaintHotspot:
    hotspot_id: str
    location: Tuple[float, float]
    location_name: Optional[str] = None
    
    complaint_count: int = 0
    unique_users: int = 0
    
    dominant_category: str = ComplaintCategory.UNKNOWN.value
    categories_distribution: Dict[str, int] = field(default_factory=dict)
    
    avg_sentiment_score: float = 0.0
    dominant_sentiment: str = SentimentType.NEUTRAL.value
    
    avg_urgency_score: float = 0.0
    overall_priority: str = PriorityLevel.LOW.value
    
    first_reported: Optional[datetime] = None
    last_reported: Optional[datetime] = None
    
    posts: List[str] = field(default_factory=list)
    
    correlated_objective_data: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "hotspot_id": self.hotspot_id,
            "location": list(self.location),
            "location_name": self.location_name,
            "complaint_count": self.complaint_count,
            "unique_users": self.unique_users,
            "dominant_category": self.dominant_category,
            "categories_distribution": self.categories_distribution,
            "avg_sentiment_score": self.avg_sentiment_score,
            "dominant_sentiment": self.dominant_sentiment,
            "avg_urgency_score": self.avg_urgency_score,
            "overall_priority": self.overall_priority,
            "first_reported": self.first_reported.isoformat() if self.first_reported else None,
            "last_reported": self.last_reported.isoformat() if self.last_reported else None,
            "has_correlated_data": self.correlated_objective_data is not None
        }


@dataclass
class CorrelationResult:
    correlation_id: str
    
    location: Tuple[float, float]
    location_name: Optional[str] = None
    
    subjective_complaint_count: int = 0
    subjective_avg_urgency: float = 0.0
    
    objective_noise_level: Optional[float] = None
    objective_noise_type: Optional[str] = None
    objective_peak_count: int = 0
    
    correlation_strength: float = 0.0
    is_significant: bool = False
    
    gap_analysis: Dict[str, Any] = field(default_factory=dict)
    is_hidden_noise: bool = False
    
    recommendations: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "correlation_id": self.correlation_id,
            "location": list(self.location),
            "location_name": self.location_name,
            "subjective_complaint_count": self.subjective_complaint_count,
            "subjective_avg_urgency": self.subjective_avg_urgency,
            "objective_noise_level": self.objective_noise_level,
            "objective_noise_type": self.objective_noise_type,
            "objective_peak_count": self.objective_peak_count,
            "correlation_strength": self.correlation_strength,
            "is_significant": self.is_significant,
            "is_hidden_noise": self.is_hidden_noise,
            "gap_analysis": self.gap_analysis,
            "recommendations": self.recommendations
        }


class ChangchunSentimentLexicon:
    def __init__(self):
        self.logger = get_logger("changchun_sentiment_lexicon")
        
        self._noise_keywords = self._initialize_noise_keywords()
        self._sentiment_lexicon = self._initialize_sentiment_lexicon()
        self._category_keywords = self._initialize_category_keywords()
        self._location_aliases = self._initialize_location_aliases()
        
        self.logger.info("Changchun Sentiment Lexicon initialized")
    
    def _initialize_noise_keywords(self) -> Dict[str, float]:
        return {
            "噪音": 1.0, "噪声": 1.0, "太吵": 0.9, "吵闹": 0.9,
            "声音大": 0.85, "扰民": 0.95, "无法入睡": 0.9, "睡不着": 0.85,
            "影响休息": 0.8, "影响学习": 0.8, "影响工作": 0.75,
            "刺耳": 0.8, "轰鸣": 0.85, "嗡嗡": 0.7, "咚咚": 0.65,
            "喇叭": 0.75, "鸣笛": 0.8, "刹车": 0.7, "发动机": 0.65,
            "施工": 0.8, "装修": 0.75, "打桩": 0.85, "钻孔": 0.8,
            "广场舞": 0.7, "音乐": 0.5, "叫卖": 0.6, "宣传车": 0.65,
            "火车": 0.6, "高铁": 0.55, "飞机": 0.6, "起飞": 0.55,
            "邻居": 0.5, "楼上": 0.55, "楼下": 0.55, "隔壁": 0.5,
        }
    
    def _initialize_sentiment_lexicon(self) -> Dict[str, Tuple[SentimentType, float]]:
        return {
            "气死我了": (SentimentType.ANGRY, 0.95),
            "受不了": (SentimentType.FRUSTRATED, 0.9),
            "太过分": (SentimentType.ANGRY, 0.85),
            "投诉": (SentimentType.NEGATIVE, 0.8),
            "举报": (SentimentType.NEGATIVE, 0.75),
            "崩溃": (SentimentType.STRESSED, 0.9),
            "烦躁": (SentimentType.STRESSED, 0.7),
            "郁闷": (SentimentType.NEGATIVE, 0.6),
            "烦躁不安": (SentimentType.STRESSED, 0.75),
            "痛苦": (SentimentType.NEGATIVE, 0.8),
            "难受": (SentimentType.NEGATIVE, 0.65),
            "糟心": (SentimentType.NEGATIVE, 0.7),
            "上火": (SentimentType.ANGRY, 0.6),
            "头疼": (SentimentType.STRESSED, 0.6),
            "无奈": (SentimentType.FRUSTRATED, 0.65),
            "无语": (SentimentType.NEGATIVE, 0.5),
            "绝望": (SentimentType.NEGATIVE, 0.9),
            "想哭": (SentimentType.NEGATIVE, 0.7),
            "抑郁": (SentimentType.STRESSED, 0.8),
            "焦虑": (SentimentType.STRESSED, 0.75),
        }
    
    def _initialize_category_keywords(self) -> Dict[str, List[str]]:
        return {
            ComplaintCategory.TRAFFIC.value: [
                "车", "汽车", "货车", "公交", "出租车", "滴滴",
                "喇叭", "鸣笛", "刹车", "发动机", "轮胎", "道路", "堵车",
                "交通", "红绿灯", "路口", "人民大街", "自由大路", "东风大街",
            ],
            ComplaintCategory.CONSTRUCTION.value: [
                "施工", "工地", "建筑", "打桩", "钻孔", "挖掘机", "铲车",
                "工程", "装修", "装璜", "敲打", "砸墙", "电锯",
                "夜间施工", "半夜施工", "凌晨施工",
            ],
            ComplaintCategory.CROWD.value: [
                "人多", "人群", "广场", "公园", "市场", "步行街",
                "叫卖", "吆喝", "促销", "摆摊", "夜市", "早市",
                "广场舞", "健身", "早操", "晚练",
            ],
            ComplaintCategory.COMMERCIAL.value: [
                "商铺", "商店", "饭店", "酒吧", "KTV", "音乐", "音响",
                "宣传车", "广播", "喇叭", "广告", "促销活动",
            ],
            ComplaintCategory.INDUSTRY.value: [
                "工厂", "企业", "车间", "生产", "制造", "机器", "设备",
                "烟囱", "排气", "鼓风机", "压缩机", "泵",
                "一汽", "汽车厂", "工业区", "开发区",
            ],
            ComplaintCategory.NEIGHBOR.value: [
                "邻居", "楼上", "楼下", "隔壁", "对门", "住户",
                "装修", "敲", "砸", "拖椅子", "脚步声", "小孩", "宠物",
            ],
            ComplaintCategory.TRANSPORT.value: [
                "火车", "高铁", "地铁", "轻轨", "飞机", "机场",
                "铁路", "轨道", "道口", "起飞", "降落", "轰鸣",
                "车站", "长春站", "龙嘉机场",
            ],
        }
    
    def _initialize_location_aliases(self) -> Dict[str, List[Tuple[float, float]]]:
        return {
            "人民广场": [(43.8700, 125.3300)],
            "火车站": [(43.8800, 125.3100)],
            "长春站": [(43.8800, 125.3100)],
            "汽车厂": [(43.8600, 125.3000)],
            "一汽": [(43.8600, 125.3000)],
            "净月": [(43.9000, 125.3500)],
            "净月潭": [(43.9000, 125.3500)],
            "南湖": [(43.8550, 125.3200)],
            "南湖公园": [(43.8550, 125.3200)],
            "桂林路": [(43.8650, 125.3250)],
            "重庆路": [(43.8750, 125.3250)],
            "红旗街": [(43.8600, 125.3100)],
            "欧亚卖场": [(43.8450, 125.2900)],
            "吉大一院": [(43.8750, 125.3150)],
        }
    
    def calculate_noise_score(self, content: str) -> float:
        score = 0.0
        matches = []
        
        for keyword, weight in self._noise_keywords.items():
            if keyword in content:
                count = content.count(keyword)
                score += weight * count
                matches.append(keyword)
        
        return min(1.0, score / 2.0)
    
    def analyze_sentiment(self, content: str) -> Tuple[SentimentType, float]:
        max_score = 0.0
        dominant_sentiment = SentimentType.NEUTRAL
        
        for keyword, (sentiment, score) in self._sentiment_lexicon.items():
            if keyword in content:
                count = content.count(keyword)
                total_score = score * count
                
                if total_score > max_score:
                    max_score = total_score
                    dominant_sentiment = sentiment
        
        return dominant_sentiment, min(1.0, max_score)
    
    def classify_category(self, content: str) -> Tuple[str, Dict[str, float]]:
        category_scores = {}
        
        for category, keywords in self._category_keywords.items():
            score = 0.0
            for keyword in keywords:
                if keyword in content:
                    count = content.count(keyword)
                    score += 0.1 * count
            
            if score > 0:
                category_scores[category] = min(1.0, score)
        
        if not category_scores:
            return ComplaintCategory.UNKNOWN.value, {}
        
        dominant_category = max(category_scores.items(), key=lambda x: x[1])[0]
        
        return dominant_category, category_scores
    
    def extract_location(self, content: str) -> Tuple[Optional[Tuple[float, float]], Optional[str]]:
        for location_name, coords_list in self._location_aliases.items():
            if location_name in content:
                return coords_list[0], location_name
        
        return None, None
    
    def extract_keywords(self, content: str) -> List[str]:
        keywords = []
        
        for keyword in self._noise_keywords:
            if keyword in content:
                keywords.append(keyword)
        
        for category, cats_keywords in self._category_keywords.items():
            for keyword in cats_keywords:
                if keyword in content and keyword not in keywords:
                    keywords.append(keyword)
        
        return list(set(keywords))


@register_service(None, lifecycle=Lifecycle.SINGLETON)
class SentimentCorrelationAnalyzer:
    def __init__(self):
        self.logger = get_logger("sentiment_correlation")
        
        self._lexicon = ChangchunSentimentLexicon()
        
        self._posts: deque = deque(maxlen=5000)
        self._hotspots: Dict[str, NoiseComplaintHotspot] = {}
        
        self._objective_data_cache: Dict[str, Dict[str, Any]] = {}
        
        self._location_grid_size = 0.01
        
        self.logger.info("SentimentCorrelationAnalyzer initialized")
    
    def analyze_post(
        self,
        post_id: str,
        content: str,
        platform: str,
        timestamp: Optional[datetime] = None,
        location: Optional[Tuple[float, float]] = None,
        location_name: Optional[str] = None,
        likes: int = 0,
        shares: int = 0,
        comments: int = 0
    ) -> SocialMediaPost:
        trace_key = performance_logger.start("analyze_sentiment_post")
        
        try:
            if timestamp is None:
                timestamp = datetime.now()
            
            if location is None or location_name is None:
                extracted_loc, extracted_name = self._lexicon.extract_location(content)
                if location is None:
                    location = extracted_loc
                if location_name is None:
                    location_name = extracted_name
            
            noise_score = self._lexicon.calculate_noise_score(content)
            sentiment, sentiment_score = self._lexicon.analyze_sentiment(content)
            category, category_scores = self._lexicon.classify_category(content)
            keywords = self._lexicon.extract_keywords(content)
            
            is_noise_complaint = noise_score > 0.3 or sentiment in [
                SentimentType.ANGRY,
                SentimentType.FRUSTRATED,
                SentimentType.STRESSED
            ] and category != ComplaintCategory.UNKNOWN.value
            
            urgency_score = self._calculate_urgency(
                sentiment,
                sentiment_score,
                noise_score,
                likes + shares + comments
            )
            
            priority = self._determine_priority(urgency_score, is_noise_complaint)
            
            post = SocialMediaPost(
                post_id=post_id,
                platform=platform,
                user_id=f"user_{hash(post_id) % 100000:06d}",
                content=content,
                timestamp=timestamp,
                location=location,
                location_name=location_name,
                sentiment=sentiment.value,
                sentiment_score=sentiment_score,
                complaint_category=category,
                is_noise_complaint=is_noise_complaint,
                keywords=keywords,
                likes=likes,
                shares=shares,
                comments=comments,
                urgency_score=urgency_score,
                priority=priority.value
            )
            
            self._posts.append(post)
            
            if is_noise_complaint and location:
                self._update_hotspots(post)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "is_noise_complaint": is_noise_complaint,
                    "category": category,
                    "sentiment": sentiment.value,
                    "urgency": urgency_score
                }
            )
            
            self.logger.info(
                f"Analyzed post: {post_id}, "
                f"noise_complaint: {is_noise_complaint}, "
                f"category: {category}, "
                f"urgency: {urgency_score:.2f}"
            )
            
            return post
            
        except Exception as e:
            performance_logger.end(trace_key, success=False)
            self.logger.error(f"Failed to analyze post: {str(e)}")
            raise DataException(
                error_code=ErrorCode.DATA_INVALID,
                message=f"Failed to analyze post: {str(e)}",
                cause=e
            )
    
    def _calculate_urgency(
        self,
        sentiment: SentimentType,
        sentiment_score: float,
        noise_score: float,
        engagement: int
    ) -> float:
        urgency = 0.0
        
        sentiment_weights = {
            SentimentType.ANGRY: 0.9,
            SentimentType.FRUSTRATED: 0.7,
            SentimentType.STRESSED: 0.6,
            SentimentType.NEGATIVE: 0.4,
            SentimentType.NEUTRAL: 0.1,
            SentimentType.POSITIVE: 0.0,
        }
        
        urgency += sentiment_weights.get(sentiment, 0.1) * sentiment_score
        
        urgency += noise_score * 0.6
        
        if engagement > 100:
            urgency += 0.2
        elif engagement > 50:
            urgency += 0.15
        elif engagement > 10:
            urgency += 0.1
        
        return min(1.0, urgency)
    
    def _determine_priority(
        self,
        urgency_score: float,
        is_noise_complaint: bool
    ) -> PriorityLevel:
        if not is_noise_complaint:
            return PriorityLevel.LOW
        
        if urgency_score >= 0.8:
            return PriorityLevel.CRITICAL
        elif urgency_score >= 0.6:
            return PriorityLevel.HIGH
        elif urgency_score >= 0.4:
            return PriorityLevel.MEDIUM
        else:
            return PriorityLevel.LOW
    
    def _update_hotspots(self, post: SocialMediaPost) -> None:
        if post.location is None:
            return
        
        grid_lat = round(post.location[0] / self._location_grid_size)
        grid_lon = round(post.location[1] / self._location_grid_size)
        hotspot_id = f"hs_{grid_lat}_{grid_lon}"
        
        if hotspot_id not in self._hotspots:
            self._hotspots[hotspot_id] = NoiseComplaintHotspot(
                hotspot_id=hotspot_id,
                location=post.location,
                location_name=post.location_name
            )
        
        hotspot = self._hotspots[hotspot_id]
        
        hotspot.complaint_count += 1
        
        user_set = set()
        for existing_post_id in hotspot.posts:
            for p in self._posts:
                if p.post_id == existing_post_id:
                    user_set.add(p.user_id)
                    break
        user_set.add(post.user_id)
        hotspot.unique_users = len(user_set)
        
        if post.complaint_category:
            hotspot.categories_distribution[post.complaint_category] = (
                hotspot.categories_distribution.get(post.complaint_category, 0) + 1
            )
        
        if hotspot.categories_distribution:
            hotspot.dominant_category = max(
                hotspot.categories_distribution.items(),
                key=lambda x: x[1]
            )[0]
        
        total_sentiment = hotspot.avg_sentiment_score * (hotspot.complaint_count - 1)
        total_sentiment += post.sentiment_score
        hotspot.avg_sentiment_score = total_sentiment / hotspot.complaint_count
        
        total_urgency = hotspot.avg_urgency_score * (hotspot.complaint_count - 1)
        total_urgency += post.urgency_score
        hotspot.avg_urgency_score = total_urgency / hotspot.complaint_count
        
        if hotspot.avg_urgency_score >= 0.7:
            hotspot.overall_priority = PriorityLevel.CRITICAL.value
        elif hotspot.avg_urgency_score >= 0.5:
            hotspot.overall_priority = PriorityLevel.HIGH.value
        elif hotspot.avg_urgency_score >= 0.3:
            hotspot.overall_priority = PriorityLevel.MEDIUM.value
        
        if hotspot.first_reported is None:
            hotspot.first_reported = post.timestamp
        hotspot.last_reported = post.timestamp
        
        hotspot.posts.append(post.post_id)
    
    def update_objective_data(
        self,
        location: Tuple[float, float],
        noise_level: float,
        noise_type: str = "traffic",
        peak_count: int = 0
    ) -> None:
        grid_lat = round(location[0] / self._location_grid_size)
        grid_lon = round(location[1] / self._location_grid_size)
        key = f"{grid_lat}_{grid_lon}"
        
        self._objective_data_cache[key] = {
            "location": location,
            "noise_level": noise_level,
            "noise_type": noise_type,
            "peak_count": peak_count,
            "updated_at": datetime.now()
        }
    
    def correlate_subjective_objective(
        self,
        hotspot_id: str
    ) -> Optional[CorrelationResult]:
        if hotspot_id not in self._hotspots:
            return None
        
        hotspot = self._hotspots[hotspot_id]
        
        grid_lat = round(hotspot.location[0] / self._location_grid_size)
        grid_lon = round(hotspot.location[1] / self._location_grid_size)
        key = f"{grid_lat}_{grid_lon}"
        
        objective_data = self._objective_data_cache.get(key)
        
        correlation_strength = 0.0
        is_significant = False
        is_hidden_noise = False
        
        gap_analysis = {}
        recommendations = []
        
        if objective_data:
            subjective_high = hotspot.avg_urgency_score >= 0.5
            objective_high = objective_data.get("noise_level", 0) >= 65.0
            
            if subjective_high and objective_high:
                correlation_strength = 0.8
                is_significant = True
                gap_analysis["status"] = "consistent"
                gap_analysis["message"] = "主观投诉与客观数据一致"
                recommendations.append("建议优先处理该区域")
                recommendations.append("可考虑增加噪音监测设备")
            elif subjective_high and not objective_high:
                correlation_strength = 0.3
                is_hidden_noise = True
                gap_analysis["status"] = "hidden_noise"
                gap_analysis["message"] = "存在隐性噪音痛点 - 主观投诉多但监测数据低"
                gap_analysis["possible_causes"] = [
                    "监测设备位置不当",
                    "噪音发生在监测时间之外",
                    "特殊噪音类型（如低频）未被有效监测",
                    "传感器灵敏度不足"
                ]
                recommendations.append("⚠️ 发现隐性噪音痛点，需重点关注")
                recommendations.append("建议在该区域进行人工噪音调查")
                recommendations.append("考虑增加监测点或延长监测时间")
                recommendations.append("检查监测设备的频率响应范围")
            elif not subjective_high and objective_high:
                correlation_strength = 0.4
                gap_analysis["status"] = "objective_only"
                gap_analysis["message"] = "客观数据显示噪音高但投诉少"
                gap_analysis["possible_causes"] = [
                    "居民已适应该噪音",
                    "噪音发生区域居民较少",
                    "该区域噪音属于可接受范围（如商业区）"
                ]
                recommendations.append("持续监测，关注投诉趋势")
                recommendations.append("可评估该区域是否需要隔音措施")
            else:
                correlation_strength = 0.1
                gap_analysis["status"] = "low_both"
                gap_analysis["message"] = "主观和客观数据均显示噪音水平低"
                recommendations.append("该区域噪音状况良好")
        else:
            gap_analysis["status"] = "no_objective_data"
            gap_analysis["message"] = "无客观数据可用于关联分析"
            recommendations.append("建议在该区域部署噪音监测设备")
        
        return CorrelationResult(
            correlation_id=f"corr_{hotspot_id}_{datetime.now().strftime('%Y%m%d%H%M%S')}",
            location=hotspot.location,
            location_name=hotspot.location_name,
            subjective_complaint_count=hotspot.complaint_count,
            subjective_avg_urgency=hotspot.avg_urgency_score,
            objective_noise_level=objective_data.get("noise_level") if objective_data else None,
            objective_noise_type=objective_data.get("noise_type") if objective_data else None,
            objective_peak_count=objective_data.get("peak_count", 0) if objective_data else 0,
            correlation_strength=correlation_strength,
            is_significant=is_significant,
            is_hidden_noise=is_hidden_noise,
            gap_analysis=gap_analysis,
            recommendations=recommendations
        )
    
    def get_top_priority_hotspots(
        self,
        limit: int = 10
    ) -> List[NoiseComplaintHotspot]:
        priority_order = {
            PriorityLevel.CRITICAL.value: 4,
            PriorityLevel.HIGH.value: 3,
            PriorityLevel.MEDIUM.value: 2,
            PriorityLevel.LOW.value: 1
        }
        
        sorted_hotspots = sorted(
            self._hotspots.values(),
            key=lambda h: (
                priority_order.get(h.overall_priority, 0),
                h.complaint_count,
                h.avg_urgency_score
            ),
            reverse=True
        )
        
        return sorted_hotspots[:limit]
    
    def get_hidden_noise_hotspots(
        self
    ) -> List[Tuple[NoiseComplaintHotspot, CorrelationResult]]:
        results = []
        
        for hotspot_id in self._hotspots:
            correlation = self.correlate_subjective_objective(hotspot_id)
            if correlation and correlation.is_hidden_noise:
                results.append((self._hotspots[hotspot_id], correlation))
        
        return results
    
    def analyze_trends(
        self,
        hours: int = 24
    ) -> Dict[str, Any]:
        now = datetime.now()
        cutoff = now - timedelta(hours=hours)
        
        recent_posts = [p for p in self._posts if p.timestamp >= cutoff]
        
        if not recent_posts:
            return {"status": "no_data"}
        
        noise_complaints = [p for p in recent_posts if p.is_noise_complaint]
        
        sentiment_distribution = {}
        for post in recent_posts:
            sentiment_distribution[post.sentiment] = sentiment_distribution.get(post.sentiment, 0) + 1
        
        category_distribution = {}
        for post in noise_complaints:
            if post.complaint_category:
                category_distribution[post.complaint_category] = category_distribution.get(post.complaint_category, 0) + 1
        
        priority_distribution = {}
        for post in noise_complaints:
            priority_distribution[post.priority] = priority_distribution.get(post.priority, 0) + 1
        
        total_engagement = sum(p.likes + p.shares + p.comments for p in recent_posts)
        
        avg_urgency = np.mean([p.urgency_score for p in noise_complaints]) if noise_complaints else 0
        
        return {
            "analysis_period_hours": hours,
            "total_posts": len(recent_posts),
            "noise_complaints": len(noise_complaints),
            "complaint_ratio": len(noise_complaints) / len(recent_posts) if recent_posts else 0,
            "sentiment_distribution": sentiment_distribution,
            "category_distribution": category_distribution,
            "priority_distribution": priority_distribution,
            "total_engagement": total_engagement,
            "avg_urgency": float(avg_urgency),
            "active_hotspots": len(self._hotspots)
        }
    
    def get_changchun_specific_insights(self) -> Dict[str, Any]:
        changchun_keywords = [
            "人民广场", "火车站", "长春站", "汽车厂", "一汽",
            "净月", "净月潭", "南湖", "桂林路", "重庆路",
            "红旗街", "欧亚卖场", "吉大一院", "自由大路",
            "东风大街", "人民大街", "工农大路"
        ]
        
        changchun_related = []
        for post in self._posts:
            if post.location_name:
                changchun_related.append(post)
            else:
                for keyword in changchun_keywords:
                    if keyword in post.content:
                        changchun_related.append(post)
                        break
        
        category_analysis = {}
        for post in changchun_related:
            if post.complaint_category:
                if post.location_name:
                    loc_key = post.location_name
                else:
                    loc_key = "其他区域"
                
                if loc_key not in category_analysis:
                    category_analysis[loc_key] = {}
                
                category_analysis[loc_key][post.complaint_category] = category_analysis[loc_key].get(
                    post.complaint_category, 0) + 1
        
        return {
            "city": "Changchun",
            "related_posts_count": len(changchun_related),
            "location_category_analysis": category_analysis,
            "active_hotspots_count": len(self._hotspots),
            "top_priority_hotspots": [h.to_dict() for h in self.get_top_priority_hotspots(5)]
        }


def get_sentiment_correlation_analyzer() -> SentimentCorrelationAnalyzer:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(SentimentCorrelationAnalyzer)
