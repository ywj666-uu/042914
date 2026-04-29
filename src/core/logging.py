"""
日志系统 - 结构化日志与请求链路追踪
支持请求ID追踪、结构化日志输出、日志级别分类
"""

import logging
import sys
import os
import uuid
import json
from typing import Optional, Dict, Any, List
from contextvars import ContextVar
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.core.settings import get_settings


request_id_var: ContextVar[Optional[str]] = ContextVar("request_id", default=None)


def get_request_id() -> Optional[str]:
    return request_id_var.get()


def set_request_id(request_id: Optional[str] = None) -> str:
    if request_id is None:
        request_id = str(uuid.uuid4())
    request_id_var.set(request_id)
    return request_id


def clear_request_id():
    request_id_var.set(None)


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = get_request_id() or "N/A"
        return True


class StructuredFormatter(logging.Formatter):
    def __init__(self, include_trace_id: bool = True, json_format: bool = False):
        super().__init__()
        self.include_trace_id = include_trace_id
        self.json_format = json_format
    
    def format(self, record):
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        if self.include_trace_id:
            log_data["request_id"] = get_request_id() or "N/A"
        
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        if hasattr(record, "extra"):
            log_data.update(record.extra)
        
        if self.json_format:
            return json.dumps(log_data, ensure_ascii=False)
        else:
            parts = [
                f"{log_data['timestamp']}",
                f"[{log_data['level']:>8}]",
                f"[{log_data['logger']}]",
                f"[req:{log_data.get('request_id', 'N/A')[:8]}]",
                f"{log_data['message']}",
            ]
            return " ".join(parts)


class LoggerFactory:
    _loggers: Dict[str, logging.Logger] = {}
    _initialized: bool = False
    
    @classmethod
    def initialize(cls):
        if cls._initialized:
            return
        
        settings = get_settings()
        log_settings = settings.logging
        
        root_logger = logging.getLogger()
        root_logger.setLevel(getattr(logging, log_settings.level))
        
        for handler in root_logger.handlers[:]:
            root_logger.removeHandler(handler)
        
        request_filter = RequestIdFilter()
        
        if log_settings.enable_console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setLevel(getattr(logging, log_settings.level))
            console_handler.addFilter(request_filter)
            
            console_formatter = StructuredFormatter(
                include_trace_id=log_settings.include_trace_id,
                json_format=log_settings.json_format
            )
            console_handler.setFormatter(console_formatter)
            root_logger.addHandler(console_handler)
        
        if log_settings.enable_file:
            log_dir = Path(log_settings.log_dir)
            if not log_dir.is_absolute():
                log_dir = Path(settings.project_root) / log_settings.log_dir
            
            log_dir.mkdir(parents=True, exist_ok=True)
            
            main_log_file = log_dir / log_settings.log_file
            file_handler = RotatingFileHandler(
                main_log_file,
                maxBytes=log_settings.max_file_size_mb * 1024 * 1024,
                backupCount=log_settings.backup_count,
                encoding="utf-8",
            )
            file_handler.setLevel(getattr(logging, log_settings.level))
            file_handler.addFilter(request_filter)
            
            file_formatter = StructuredFormatter(
                include_trace_id=log_settings.include_trace_id,
                json_format=log_settings.json_format
            )
            file_handler.setFormatter(file_formatter)
            root_logger.addHandler(file_handler)
            
            error_log_file = log_dir / log_settings.error_log_file
            error_handler = RotatingFileHandler(
                error_log_file,
                maxBytes=log_settings.max_file_size_mb * 1024 * 1024,
                backupCount=log_settings.backup_count,
                encoding="utf-8",
            )
            error_handler.setLevel(logging.ERROR)
            error_handler.addFilter(request_filter)
            error_handler.setFormatter(file_formatter)
            root_logger.addHandler(error_handler)
        
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("uvicorn.error").setLevel(logging.WARNING)
        
        cls._initialized = True
    
    @classmethod
    def get_logger(cls, name: str) -> logging.Logger:
        if not cls._initialized:
            cls.initialize()
        
        if name not in cls._loggers:
            logger = logging.getLogger(name)
            cls._loggers[name] = logger
        
        return cls._loggers[name]


def get_logger(name: str) -> logging.Logger:
    return LoggerFactory.get_logger(name)


class LogContext:
    def __init__(self, request_id: Optional[str] = None):
        self.request_id = request_id
        self.previous_id: Optional[str] = None
    
    def __enter__(self):
        self.previous_id = get_request_id()
        set_request_id(self.request_id)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.previous_id is not None:
            request_id_var.set(self.previous_id)
        else:
            clear_request_id()
        return False


def log_with_context(
    logger: logging.Logger,
    level: str,
    message: str,
    extra: Optional[Dict[str, Any]] = None,
    exc_info: bool = False,
):
    log_level = getattr(logging, level.upper(), logging.INFO)
    
    if extra:
        record_extra = {"extra": extra}
    else:
        record_extra = {}
    
    logger.log(log_level, message, exc_info=exc_info, **record_extra)


class PerformanceLogger:
    def __init__(self, logger_name: str = "performance"):
        self.logger = get_logger(logger_name)
        self.start_times: Dict[str, datetime] = {}
    
    def start(self, operation: str) -> str:
        trace_id = str(uuid.uuid4())[:12]
        key = f"{operation}:{trace_id}"
        self.start_times[key] = datetime.now()
        
        self.logger.info(
            f"Operation started: {operation}",
            extra={
                "operation": operation,
                "trace_id": trace_id,
                "event": "start"
            }
        )
        
        return key
    
    def end(self, key: str, success: bool = True, extra: Optional[Dict[str, Any]] = None):
        if key not in self.start_times:
            self.logger.warning(f"Unknown operation key: {key}")
            return
        
        start_time = self.start_times.pop(key)
        end_time = datetime.now()
        duration_ms = (end_time - start_time).total_seconds() * 1000
        
        operation = key.split(":")[0]
        
        log_data = {
            "operation": operation,
            "trace_id": key.split(":")[1] if ":" in key else key,
            "duration_ms": round(duration_ms, 2),
            "success": success,
            "event": "end"
        }
        
        if extra:
            log_data.update(extra)
        
        if success:
            self.logger.info(
                f"Operation completed: {operation} in {duration_ms:.2f}ms",
                extra=log_data
            )
        else:
            self.logger.warning(
                f"Operation failed: {operation} in {duration_ms:.2f}ms",
                extra=log_data
            )
        
        return duration_ms


performance_logger = PerformanceLogger()


class ErrorLogger:
    def __init__(self, logger_name: str = "error"):
        self.logger = get_logger(logger_name)
    
    def log_exception(
        self,
        exc: Exception,
        context: Optional[str] = None,
        extra: Optional[Dict[str, Any]] = None,
    ):
        from src.core.errors import BaseAppException
        
        if isinstance(exc, BaseAppException):
            error_detail = exc.to_error_detail()
            log_data = {
                "error_code": error_detail.error_code,
                "category": error_detail.category.value,
                "retryable": error_detail.retryable,
                "details": error_detail.details,
            }
        else:
            log_data = {
                "error_code": "UNK_001",
                "category": "UNKNOWN",
                "details": str(exc),
            }
        
        if extra:
            log_data.update(extra)
        
        message = f"Exception in {context}" if context else "Exception occurred"
        
        self.logger.error(
            message,
            exc_info=True,
            extra=log_data
        )


error_logger = ErrorLogger()


logger = get_logger("app")
