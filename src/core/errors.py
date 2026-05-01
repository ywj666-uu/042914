"""
错误处理模块 - 精细化错误码与异常分类
定义系统所有可能的错误类型和对应的错误码
"""

import sys
import traceback
from typing import Dict, Any, Optional, List, Type
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime


class ErrorCategory(Enum):
    AUDIO = "AUDIO"
    MODEL = "MODEL"
    DATA = "DATA"
    NETWORK = "NETWORK"
    CONFIG = "CONFIG"
    VALIDATION = "VALIDATION"
    TASK = "TASK"
    SYSTEM = "SYSTEM"
    UNKNOWN = "UNKNOWN"


class ErrorCode:
    AUDIO_READ_ERROR = "AUDIO_001"
    AUDIO_DECODE_ERROR = "AUDIO_002"
    AUDIO_FORMAT_ERROR = "AUDIO_003"
    AUDIO_DURATION_ERROR = "AUDIO_004"
    AUDIO_SAMPLERATE_ERROR = "AUDIO_005"
    AUDIO_FILE_TOO_LARGE = "AUDIO_006"
    AUDIO_CORRUPTED = "AUDIO_007"
    AUDIO_NO_SIGNAL = "AUDIO_008"
    
    MODEL_LOAD_ERROR = "MODEL_001"
    MODEL_INFERENCE_ERROR = "MODEL_002"
    MODEL_VERSION_MISMATCH = "MODEL_003"
    MODEL_NOT_FOUND = "MODEL_004"
    MODEL_NOT_INITIALIZED = "MODEL_005"
    MODEL_GPU_ERROR = "MODEL_006"
    MODEL_PREDICTION_TIMEOUT = "MODEL_007"
    
    DATA_MISSING = "DATA_001"
    DATA_INVALID = "DATA_002"
    DATA_INTEGRITY_ERROR = "DATA_003"
    DATA_SCHEMA_ERROR = "DATA_004"
    DATA_RANGE_ERROR = "DATA_005"
    
    NETWORK_TIMEOUT = "NET_001"
    NETWORK_CONNECTION_ERROR = "NET_002"
    NETWORK_API_ERROR = "NET_003"
    NETWORK_AUTH_ERROR = "NET_004"
    NETWORK_RATE_LIMIT = "NET_005"
    
    CONFIG_MISSING = "CONFIG_001"
    CONFIG_INVALID = "CONFIG_002"
    CONFIG_TYPE_ERROR = "CONFIG_003"
    CONFIG_PATH_ERROR = "CONFIG_004"
    
    VALIDATION_FIELD_ERROR = "VAL_001"
    VALIDATION_RANGE_ERROR = "VAL_002"
    VALIDATION_FORMAT_ERROR = "VAL_003"
    VALIDATION_REQUIRED = "VAL_004"
    
    TASK_SUBMIT_ERROR = "TASK_001"
    TASK_TIMEOUT = "TASK_002"
    TASK_CANCELLED = "TASK_003"
    TASK_FAILED = "TASK_004"
    TASK_NOT_FOUND = "TASK_005"
    
    SYSTEM_MEMORY_ERROR = "SYS_001"
    SYSTEM_DISK_FULL = "SYS_002"
    SYSTEM_PERMISSION_ERROR = "SYS_003"
    SYSTEM_RESOURCE_EXHAUSTED = "SYS_004"
    
    UNKNOWN_ERROR = "UNK_001"


ERROR_MESSAGES: Dict[str, str] = {
    ErrorCode.AUDIO_READ_ERROR: "无法读取音频文件",
    ErrorCode.AUDIO_DECODE_ERROR: "音频解码失败",
    ErrorCode.AUDIO_FORMAT_ERROR: "不支持的音频格式",
    ErrorCode.AUDIO_DURATION_ERROR: "音频时长不符合要求",
    ErrorCode.AUDIO_SAMPLERATE_ERROR: "采样率不兼容",
    ErrorCode.AUDIO_FILE_TOO_LARGE: "音频文件过大",
    ErrorCode.AUDIO_CORRUPTED: "音频文件已损坏",
    ErrorCode.AUDIO_NO_SIGNAL: "音频信号为空或静音",
    
    ErrorCode.MODEL_LOAD_ERROR: "模型加载失败",
    ErrorCode.MODEL_INFERENCE_ERROR: "模型推理异常",
    ErrorCode.MODEL_VERSION_MISMATCH: "模型版本不匹配",
    ErrorCode.MODEL_NOT_FOUND: "模型文件不存在",
    ErrorCode.MODEL_NOT_INITIALIZED: "模型未初始化",
    ErrorCode.MODEL_GPU_ERROR: "GPU推理错误",
    ErrorCode.MODEL_PREDICTION_TIMEOUT: "模型预测超时",
    
    ErrorCode.DATA_MISSING: "缺少必要数据",
    ErrorCode.DATA_INVALID: "数据格式无效",
    ErrorCode.DATA_INTEGRITY_ERROR: "数据完整性校验失败",
    ErrorCode.DATA_SCHEMA_ERROR: "数据模式不匹配",
    ErrorCode.DATA_RANGE_ERROR: "数据超出有效范围",
    
    ErrorCode.NETWORK_TIMEOUT: "网络请求超时",
    ErrorCode.NETWORK_CONNECTION_ERROR: "网络连接失败",
    ErrorCode.NETWORK_API_ERROR: "API调用失败",
    ErrorCode.NETWORK_AUTH_ERROR: "API认证失败",
    ErrorCode.NETWORK_RATE_LIMIT: "API请求频率超限",
    
    ErrorCode.CONFIG_MISSING: "缺少配置项",
    ErrorCode.CONFIG_INVALID: "配置值无效",
    ErrorCode.CONFIG_TYPE_ERROR: "配置类型错误",
    ErrorCode.CONFIG_PATH_ERROR: "配置路径无效",
    
    ErrorCode.VALIDATION_FIELD_ERROR: "字段验证失败",
    ErrorCode.VALIDATION_RANGE_ERROR: "值超出有效范围",
    ErrorCode.VALIDATION_FORMAT_ERROR: "格式验证失败",
    ErrorCode.VALIDATION_REQUIRED: "缺少必填字段",
    
    ErrorCode.TASK_SUBMIT_ERROR: "任务提交失败",
    ErrorCode.TASK_TIMEOUT: "任务执行超时",
    ErrorCode.TASK_CANCELLED: "任务已取消",
    ErrorCode.TASK_FAILED: "任务执行失败",
    ErrorCode.TASK_NOT_FOUND: "任务不存在",
    
    ErrorCode.SYSTEM_MEMORY_ERROR: "内存不足",
    ErrorCode.SYSTEM_DISK_FULL: "磁盘空间不足",
    ErrorCode.SYSTEM_PERMISSION_ERROR: "权限不足",
    ErrorCode.SYSTEM_RESOURCE_EXHAUSTED: "系统资源耗尽",
    
    ErrorCode.UNKNOWN_ERROR: "未知错误",
}

ERROR_CATEGORIES: Dict[str, ErrorCategory] = {
    ErrorCode.AUDIO_READ_ERROR: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_DECODE_ERROR: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_FORMAT_ERROR: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_DURATION_ERROR: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_SAMPLERATE_ERROR: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_FILE_TOO_LARGE: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_CORRUPTED: ErrorCategory.AUDIO,
    ErrorCode.AUDIO_NO_SIGNAL: ErrorCategory.AUDIO,
    
    ErrorCode.MODEL_LOAD_ERROR: ErrorCategory.MODEL,
    ErrorCode.MODEL_INFERENCE_ERROR: ErrorCategory.MODEL,
    ErrorCode.MODEL_VERSION_MISMATCH: ErrorCategory.MODEL,
    ErrorCode.MODEL_NOT_FOUND: ErrorCategory.MODEL,
    ErrorCode.MODEL_NOT_INITIALIZED: ErrorCategory.MODEL,
    ErrorCode.MODEL_GPU_ERROR: ErrorCategory.MODEL,
    ErrorCode.MODEL_PREDICTION_TIMEOUT: ErrorCategory.MODEL,
    
    ErrorCode.DATA_MISSING: ErrorCategory.DATA,
    ErrorCode.DATA_INVALID: ErrorCategory.DATA,
    ErrorCode.DATA_INTEGRITY_ERROR: ErrorCategory.DATA,
    ErrorCode.DATA_SCHEMA_ERROR: ErrorCategory.DATA,
    ErrorCode.DATA_RANGE_ERROR: ErrorCategory.DATA,
    
    ErrorCode.NETWORK_TIMEOUT: ErrorCategory.NETWORK,
    ErrorCode.NETWORK_CONNECTION_ERROR: ErrorCategory.NETWORK,
    ErrorCode.NETWORK_API_ERROR: ErrorCategory.NETWORK,
    ErrorCode.NETWORK_AUTH_ERROR: ErrorCategory.NETWORK,
    ErrorCode.NETWORK_RATE_LIMIT: ErrorCategory.NETWORK,
    
    ErrorCode.CONFIG_MISSING: ErrorCategory.CONFIG,
    ErrorCode.CONFIG_INVALID: ErrorCategory.CONFIG,
    ErrorCode.CONFIG_TYPE_ERROR: ErrorCategory.CONFIG,
    ErrorCode.CONFIG_PATH_ERROR: ErrorCategory.CONFIG,
    
    ErrorCode.VALIDATION_FIELD_ERROR: ErrorCategory.VALIDATION,
    ErrorCode.VALIDATION_RANGE_ERROR: ErrorCategory.VALIDATION,
    ErrorCode.VALIDATION_FORMAT_ERROR: ErrorCategory.VALIDATION,
    ErrorCode.VALIDATION_REQUIRED: ErrorCategory.VALIDATION,
    
    ErrorCode.TASK_SUBMIT_ERROR: ErrorCategory.TASK,
    ErrorCode.TASK_TIMEOUT: ErrorCategory.TASK,
    ErrorCode.TASK_CANCELLED: ErrorCategory.TASK,
    ErrorCode.TASK_FAILED: ErrorCategory.TASK,
    ErrorCode.TASK_NOT_FOUND: ErrorCategory.TASK,
    
    ErrorCode.SYSTEM_MEMORY_ERROR: ErrorCategory.SYSTEM,
    ErrorCode.SYSTEM_DISK_FULL: ErrorCategory.SYSTEM,
    ErrorCode.SYSTEM_PERMISSION_ERROR: ErrorCategory.SYSTEM,
    ErrorCode.SYSTEM_RESOURCE_EXHAUSTED: ErrorCategory.SYSTEM,
    
    ErrorCode.UNKNOWN_ERROR: ErrorCategory.UNKNOWN,
}


@dataclass
class ErrorDetail:
    error_code: str
    message: str
    category: ErrorCategory
    timestamp: datetime = field(default_factory=datetime.now)
    request_id: Optional[str] = None
    details: Dict[str, Any] = field(default_factory=dict)
    stack_trace: Optional[str] = None
    retryable: bool = False
    retry_count: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "error_code": self.error_code,
            "message": self.message,
            "category": self.category.value,
            "timestamp": self.timestamp.isoformat(),
            "request_id": self.request_id,
            "details": self.details,
            "stack_trace": self.stack_trace,
            "retryable": self.retryable,
            "retry_count": self.retry_count,
        }


class BaseAppException(Exception):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        request_id: Optional[str] = None,
        cause: Optional[Exception] = None,
        retryable: bool = False,
    ):
        self.error_code = error_code
        self.message = message or ERROR_MESSAGES.get(error_code, "未知错误")
        self.details = details or {}
        self.request_id = request_id
        self.cause = cause
        self.retryable = retryable
        
        self.category = ERROR_CATEGORIES.get(error_code, ErrorCategory.UNKNOWN)
        
        self.stack_trace = None
        if cause is not None:
            self.stack_trace = "".join(
                traceback.format_exception(type(cause), cause, cause.__traceback__)
            )
        
        super().__init__(self.message)
    
    def to_error_detail(self) -> ErrorDetail:
        return ErrorDetail(
            error_code=self.error_code,
            message=self.message,
            category=self.category,
            request_id=self.request_id,
            details=self.details,
            stack_trace=self.stack_trace,
            retryable=self.retryable,
        )
    
    def to_dict(self) -> Dict[str, Any]:
        return self.to_error_detail().to_dict()


class AudioException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        file_path: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if file_path:
            details["file_path"] = file_path
        super().__init__(error_code, message, details, **kwargs)


class ModelException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        model_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if model_name:
            details["model_name"] = model_name
        super().__init__(error_code, message, details, **kwargs)


class DataException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        field_name: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if field_name:
            details["field_name"] = field_name
        super().__init__(error_code, message, details, **kwargs)


class NetworkException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        url: Optional[str] = None,
        status_code: Optional[int] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if url:
            details["url"] = url
        if status_code is not None:
            details["status_code"] = status_code
        
        retryable = kwargs.pop("retryable", True)
        super().__init__(error_code, message, details, retryable=retryable, **kwargs)


class ConfigException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        config_key: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if config_key:
            details["config_key"] = config_key
        super().__init__(error_code, message, details, **kwargs)


class ValidationException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        field_errors: Optional[Dict[str, List[str]]] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if field_errors:
            details["field_errors"] = field_errors
        super().__init__(error_code, message, details, **kwargs)


class TaskException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        task_id: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if task_id:
            details["task_id"] = task_id
        super().__init__(error_code, message, details, **kwargs)


class SystemException(BaseAppException):
    def __init__(
        self,
        error_code: str,
        message: Optional[str] = None,
        resource_type: Optional[str] = None,
        details: Optional[Dict[str, Any]] = None,
        **kwargs,
    ):
        details = details or {}
        if resource_type:
            details["resource_type"] = resource_type
        super().__init__(error_code, message, details, **kwargs)


def exception_from_error_code(
    error_code: str,
    message: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> BaseAppException:
    category = ERROR_CATEGORIES.get(error_code, ErrorCategory.UNKNOWN)
    
    exception_map: Dict[ErrorCategory, Type[BaseAppException]] = {
        ErrorCategory.AUDIO: AudioException,
        ErrorCategory.MODEL: ModelException,
        ErrorCategory.DATA: DataException,
        ErrorCategory.NETWORK: NetworkException,
        ErrorCategory.CONFIG: ConfigException,
        ErrorCategory.VALIDATION: ValidationException,
        ErrorCategory.TASK: TaskException,
        ErrorCategory.SYSTEM: SystemException,
        ErrorCategory.UNKNOWN: BaseAppException,
    }
    
    exception_class = exception_map.get(category, BaseAppException)
    return exception_class(error_code, message, details=details, **kwargs)


def wrap_exception(
    exc: Exception,
    error_code: Optional[str] = None,
    message: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
    **kwargs,
) -> BaseAppException:
    if isinstance(exc, BaseAppException):
        return exc
    
    if error_code is None:
        if isinstance(exc, (MemoryError,)):
            error_code = ErrorCode.SYSTEM_MEMORY_ERROR
        elif isinstance(exc, (PermissionError,)):
            error_code = ErrorCode.SYSTEM_PERMISSION_ERROR
        elif isinstance(exc, (OSError, IOError)):
            error_code = ErrorCode.AUDIO_READ_ERROR
        elif isinstance(exc, (ValueError,)):
            error_code = ErrorCode.VALIDATION_FIELD_ERROR
        elif isinstance(exc, (TypeError,)):
            error_code = ErrorCode.CONFIG_TYPE_ERROR
        else:
            error_code = ErrorCode.UNKNOWN_ERROR
    
    return exception_from_error_code(
        error_code,
        message or str(exc),
        details,
        cause=exc,
        **kwargs,
    )
