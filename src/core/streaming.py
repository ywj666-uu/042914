"""
实时流处理模块 - 支持Kafka和RabbitMQ
用于处理长春市传感器数据的高可用实时流处理
"""

import json
import uuid
import time
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict, field
from datetime import datetime
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union
from collections import deque
from contextlib import contextmanager

from src.core.settings import get_settings, StreamingSettings
from src.core.errors import NetworkException, ErrorCode, BaseAppException
from src.core.logging import get_logger, performance_logger
from src.core.container import register_service, Lifecycle

T = TypeVar('T')


class StreamMessageType(Enum):
    AUDIO_DATA = "audio_data"
    WEATHER_DATA = "weather_data"
    PEOPLE_FLOW = "people_flow"
    PREDICTION = "prediction"
    NOTIFICATION = "notification"
    HEARTBEAT = "heartbeat"


class StreamStatus(Enum):
    PRODUCING = "producing"
    CONSUMING = "consuming"
    DISCONNECTED = "disconnected"
    RECONNECTING = "reconnecting"
    ERROR = "error"


@dataclass
class StreamMessage:
    message_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    message_type: str = StreamMessageType.AUDIO_DATA.value
    sensor_id: str = ""
    location: Tuple[float, float] = (0.0, 0.0)
    timestamp: datetime = field(default_factory=datetime.now)
    payload: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    retry_count: int = 0
    is_acknowledged: bool = False
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "message_id": self.message_id,
            "message_type": self.message_type,
            "sensor_id": self.sensor_id,
            "location": list(self.location),
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "payload": self.payload,
            "metadata": self.metadata,
            "retry_count": self.retry_count,
            "is_acknowledged": self.is_acknowledged
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "StreamMessage":
        timestamp = data.get("timestamp")
        if timestamp and isinstance(timestamp, str):
            try:
                timestamp = datetime.fromisoformat(timestamp)
            except ValueError:
                timestamp = datetime.now()
        
        location = data.get("location", [0.0, 0.0])
        if isinstance(location, list) and len(location) >= 2:
            location = (float(location[0]), float(location[1]))
        else:
            location = (0.0, 0.0)
        
        return cls(
            message_id=data.get("message_id", str(uuid.uuid4())),
            message_type=data.get("message_type", StreamMessageType.AUDIO_DATA.value),
            sensor_id=data.get("sensor_id", ""),
            location=location,
            timestamp=timestamp,
            payload=data.get("payload", {}),
            metadata=data.get("metadata", {}),
            retry_count=data.get("retry_count", 0),
            is_acknowledged=data.get("is_acknowledged", False)
        )


class BaseStreamClient(ABC):
    @abstractmethod
    def connect(self) -> bool:
        pass
    
    @abstractmethod
    def disconnect(self) -> None:
        pass
    
    @abstractmethod
    def produce(self, topic: str, message: StreamMessage) -> bool:
        pass
    
    @abstractmethod
    def consume(self, topic: str, timeout_ms: int = 1000) -> Optional[StreamMessage]:
        pass
    
    @abstractmethod
    def consume_batch(self, topic: str, max_count: int = 100, timeout_ms: int = 1000) -> List[StreamMessage]:
        pass
    
    @abstractmethod
    def get_status(self) -> StreamStatus:
        pass
    
    @abstractmethod
    def is_connected(self) -> bool:
        pass


class MockStreamClient(BaseStreamClient):
    def __init__(self, buffer_size: int = 1000):
        self._buffers: Dict[str, deque] = {}
        self._buffer_size = buffer_size
        self._connected = False
        self._lock = threading.RLock()
        self.logger = get_logger("mock_stream")
    
    def _get_buffer(self, topic: str) -> deque:
        with self._lock:
            if topic not in self._buffers:
                self._buffers[topic] = deque(maxlen=self._buffer_size)
            return self._buffers[topic]
    
    def connect(self) -> bool:
        self._connected = True
        self.logger.info("Mock stream client connected (in-memory buffer)")
        return True
    
    def disconnect(self) -> None:
        with self._lock:
            self._connected = False
            self._buffers.clear()
        self.logger.info("Mock stream client disconnected")
    
    def produce(self, topic: str, message: StreamMessage) -> bool:
        if not self._connected:
            return False
        
        try:
            buffer = self._get_buffer(topic)
            with self._lock:
                buffer.append(message)
            self.logger.debug(f"Produced message to topic {topic}: {message.message_id}")
            return True
        except Exception as e:
            self.logger.error(f"Failed to produce message: {str(e)}")
            return False
    
    def consume(self, topic: str, timeout_ms: int = 1000) -> Optional[StreamMessage]:
        if not self._connected:
            return None
        
        buffer = self._get_buffer(topic)
        start_time = time.time()
        timeout_sec = timeout_ms / 1000.0
        
        while time.time() - start_time < timeout_sec:
            with self._lock:
                if buffer:
                    message = buffer.popleft()
                    self.logger.debug(f"Consumed message from topic {topic}: {message.message_id}")
                    return message
            time.sleep(0.01)
        
        return None
    
    def consume_batch(self, topic: str, max_count: int = 100, timeout_ms: int = 1000) -> List[StreamMessage]:
        if not self._connected:
            return []
        
        buffer = self._get_buffer(topic)
        messages = []
        
        with self._lock:
            count = min(max_count, len(buffer))
            for _ in range(count):
                if buffer:
                    messages.append(buffer.popleft())
        
        if messages:
            self.logger.debug(f"Consumed {len(messages)} messages from topic {topic}")
        
        return messages
    
    def get_status(self) -> StreamStatus:
        if self._connected:
            return StreamStatus.PRODUCING
        return StreamStatus.DISCONNECTED
    
    def is_connected(self) -> bool:
        return self._connected
    
    def __len__(self, topic: Optional[str] = None) -> int:
        if topic:
            return len(self._get_buffer(topic))
        return sum(len(b) for b in self._buffers.values())


class KafkaStreamClient(BaseStreamClient):
    def __init__(self, settings: StreamingSettings):
        self.settings = settings
        self.logger = get_logger("kafka_stream")
        self._producer = None
        self._consumers: Dict[str, Any] = {}
        self._connected = False
        self._status = StreamStatus.DISCONNECTED
        self._lock = threading.RLock()
        
        try:
            from kafka import KafkaProducer, KafkaConsumer
            self._kafka_available = True
        except ImportError:
            self.logger.warning("kafka-python not installed. Using mock mode.")
            self._kafka_available = False
    
    def _get_producer_config(self) -> Dict[str, Any]:
        return {
            'bootstrap_servers': self.settings.kafka_bootstrap_servers,
            'acks': self.settings.producer_acks,
            'retries': self.settings.producer_retries,
            'linger_ms': self.settings.producer_linger_ms,
            'batch_size': self.settings.producer_batch_size,
            'max_request_size': self.settings.producer_max_request_size,
            'compression_type': self.settings.message_compression,
            'value_serializer': lambda v: json.dumps(v).encode('utf-8'),
        }
    
    def _get_consumer_config(self, topic: str) -> Dict[str, Any]:
        return {
            'bootstrap_servers': self.settings.kafka_bootstrap_servers,
            'group_id': self.settings.kafka_group_id,
            'auto_offset_reset': self.settings.kafka_auto_offset_reset,
            'max_poll_records': self.settings.kafka_max_poll_records,
            'enable_auto_commit': self.settings.consumer_auto_commit,
            'auto_commit_interval_ms': self.settings.consumer_commit_interval_ms,
            'session_timeout_ms': self.settings.consumer_session_timeout_ms,
            'value_deserializer': lambda v: json.loads(v.decode('utf-8')),
        }
    
    def connect(self) -> bool:
        if not self._kafka_available:
            self.logger.warning("Kafka not available, using mock client")
            return False
        
        try:
            with self._lock:
                from kafka import KafkaProducer
                
                self._status = StreamStatus.RECONNECTING
                self.logger.info(f"Connecting to Kafka: {self.settings.kafka_bootstrap_servers}")
                
                self._producer = KafkaProducer(**self._get_producer_config())
                
                self._connected = True
                self._status = StreamStatus.PRODUCING
                self.logger.info("Kafka producer connected successfully")
                
                return True
                
        except Exception as e:
            self._status = StreamStatus.ERROR
            self.logger.error(f"Failed to connect to Kafka: {str(e)}")
            return False
    
    def disconnect(self) -> None:
        with self._lock:
            if self._producer:
                try:
                    self._producer.flush()
                    self._producer.close()
                except Exception as e:
                    self.logger.error(f"Error closing Kafka producer: {str(e)}")
            
            for topic, consumer in self._consumers.items():
                try:
                    consumer.close()
                except Exception as e:
                    self.logger.error(f"Error closing Kafka consumer for {topic}: {str(e)}")
            
            self._producer = None
            self._consumers.clear()
            self._connected = False
            self._status = StreamStatus.DISCONNECTED
        
        self.logger.info("Kafka client disconnected")
    
    def produce(self, topic: str, message: StreamMessage) -> bool:
        if not self._connected or not self._producer:
            return False
        
        try:
            trace_key = performance_logger.start("kafka_produce")
            
            message_dict = message.to_dict()
            future = self._producer.send(topic, value=message_dict)
            future.get(timeout=10.0)
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "topic": topic,
                    "message_id": message.message_id,
                    "message_type": message.message_type
                }
            )
            
            self.logger.debug(f"Produced message to {topic}: {message.message_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to produce message to {topic}: {str(e)}")
            return False
    
    def _get_or_create_consumer(self, topic: str) -> Any:
        with self._lock:
            if topic not in self._consumers:
                from kafka import KafkaConsumer
                
                consumer = KafkaConsumer(topic, **self._get_consumer_config(topic))
                self._consumers[topic] = consumer
            
            return self._consumers[topic]
    
    def consume(self, topic: str, timeout_ms: int = 1000) -> Optional[StreamMessage]:
        if not self._connected:
            return None
        
        try:
            consumer = self._get_or_create_consumer(topic)
            
            records = consumer.poll(timeout_ms=timeout_ms, max_records=1)
            
            if records:
                for topic_partition, record_list in records.items():
                    for record in record_list:
                        message = StreamMessage.from_dict(record.value)
                        self.logger.debug(f"Consumed message from {topic}: {message.message_id}")
                        return message
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error consuming from {topic}: {str(e)}")
            return None
    
    def consume_batch(self, topic: str, max_count: int = 100, timeout_ms: int = 1000) -> List[StreamMessage]:
        if not self._connected:
            return []
        
        try:
            consumer = self._get_or_create_consumer(topic)
            
            records = consumer.poll(timeout_ms=timeout_ms, max_records=max_count)
            
            messages = []
            if records:
                for topic_partition, record_list in records.items():
                    for record in record_list:
                        message = StreamMessage.from_dict(record.value)
                        messages.append(message)
            
            if messages:
                self.logger.debug(f"Consumed {len(messages)} messages from {topic}")
            
            return messages
            
        except Exception as e:
            self.logger.error(f"Error consuming batch from {topic}: {str(e)}")
            return []
    
    def get_status(self) -> StreamStatus:
        return self._status
    
    def is_connected(self) -> bool:
        return self._connected and self._producer is not None


class RabbitMQStreamClient(BaseStreamClient):
    def __init__(self, settings: StreamingSettings):
        self.settings = settings
        self.logger = get_logger("rabbitmq_stream")
        self._connection = None
        self._channels: Dict[str, Any] = {}
        self._connected = False
        self._status = StreamStatus.DISCONNECTED
        self._lock = threading.RLock()
        
        try:
            import pika
            self._pika_available = True
        except ImportError:
            self.logger.warning("pika not installed. Using mock mode.")
            self._pika_available = False
    
    def _get_connection_params(self):
        import pika
        return pika.ConnectionParameters(
            host=self.settings.rabbitmq_host,
            port=self.settings.rabbitmq_port,
            virtual_host=self.settings.rabbitmq_vhost,
            credentials=pika.PlainCredentials(
                username=self.settings.rabbitmq_username,
                password=self.settings.rabbitmq_password
            ),
            heartbeat=self.settings.rabbitmq_heartbeat,
            connection_attempts=self.settings.producer_retries,
            retry_delay=1.0
        )
    
    def connect(self) -> bool:
        if not self._pika_available:
            self.logger.warning("RabbitMQ not available, using mock client")
            return False
        
        try:
            with self._lock:
                import pika
                
                self._status = StreamStatus.RECONNECTING
                self.logger.info(
                    f"Connecting to RabbitMQ: {self.settings.rabbitmq_host}:{self.settings.rabbitmq_port}"
                )
                
                self._connection = pika.BlockingConnection(self._get_connection_params())
                
                self._connected = True
                self._status = StreamStatus.PRODUCING
                self.logger.info("RabbitMQ connected successfully")
                
                return True
                
        except Exception as e:
            self._status = StreamStatus.ERROR
            self.logger.error(f"Failed to connect to RabbitMQ: {str(e)}")
            return False
    
    def disconnect(self) -> None:
        with self._lock:
            self._channels.clear()
            
            if self._connection and not self._connection.is_closed:
                try:
                    self._connection.close()
                except Exception as e:
                    self.logger.error(f"Error closing RabbitMQ connection: {str(e)}")
            
            self._connection = None
            self._connected = False
            self._status = StreamStatus.DISCONNECTED
        
        self.logger.info("RabbitMQ client disconnected")
    
    def _get_or_create_channel(self, topic: str) -> Any:
        import pika
        
        with self._lock:
            if topic not in self._channels or self._channels[topic].is_closed:
                if self._connection is None or self._connection.is_closed:
                    self.connect()
                
                channel = self._connection.channel()
                channel.queue_declare(queue=topic, durable=True)
                channel.exchange_declare(exchange=topic, exchange_type='direct', durable=True)
                channel.queue_bind(exchange=topic, queue=topic, routing_key=topic)
                
                self._channels[topic] = channel
            
            return self._channels[topic]
    
    def produce(self, topic: str, message: StreamMessage) -> bool:
        if not self._connected:
            return False
        
        try:
            trace_key = performance_logger.start("rabbitmq_produce")
            
            import pika
            
            channel = self._get_or_create_channel(topic)
            
            message_dict = message.to_dict()
            message_body = json.dumps(message_dict)
            
            properties = pika.BasicProperties(
                delivery_mode=pika.DeliveryMode.Persistent,
                content_type='application/json',
                message_id=message.message_id,
                timestamp=int(time.time())
            )
            
            channel.basic_publish(
                exchange=topic,
                routing_key=topic,
                body=message_body,
                properties=properties
            )
            
            performance_logger.end(
                trace_key,
                success=True,
                extra={
                    "topic": topic,
                    "message_id": message.message_id,
                    "message_type": message.message_type
                }
            )
            
            self.logger.debug(f"Published message to {topic}: {message.message_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to publish message to {topic}: {str(e)}")
            self._status = StreamStatus.ERROR
            return False
    
    def consume(self, topic: str, timeout_ms: int = 1000) -> Optional[StreamMessage]:
        if not self._connected:
            return None
        
        try:
            channel = self._get_or_create_channel(topic)
            
            for method_frame, properties, body in channel.consume(
                queue=topic,
                inactivity_timeout=timeout_ms / 1000.0,
                auto_ack=True
            ):
                if method_frame:
                    message_dict = json.loads(body.decode('utf-8'))
                    message = StreamMessage.from_dict(message_dict)
                    
                    self.logger.debug(f"Consumed message from {topic}: {message.message_id}")
                    return message
            
            return None
            
        except Exception as e:
            self.logger.error(f"Error consuming from {topic}: {str(e)}")
            return None
    
    def consume_batch(self, topic: str, max_count: int = 100, timeout_ms: int = 1000) -> List[StreamMessage]:
        if not self._connected:
            return []
        
        try:
            channel = self._get_or_create_channel(topic)
            messages = []
            start_time = time.time()
            timeout_sec = timeout_ms / 1000.0
            
            for method_frame, properties, body in channel.consume(
                queue=topic,
                inactivity_timeout=0.1,
                auto_ack=True
            ):
                if method_frame:
                    message_dict = json.loads(body.decode('utf-8'))
                    message = StreamMessage.from_dict(message_dict)
                    messages.append(message)
                    
                    if len(messages) >= max_count:
                        break
                elif time.time() - start_time > timeout_sec:
                    break
            
            if messages:
                self.logger.debug(f"Consumed {len(messages)} messages from {topic}")
            
            return messages
            
        except Exception as e:
            self.logger.error(f"Error consuming batch from {topic}: {str(e)}")
            return []
    
    def get_status(self) -> StreamStatus:
        return self._status
    
    def is_connected(self) -> bool:
        return (
            self._connected and 
            self._connection is not None and 
            not self._connection.is_closed
        )


@register_service(StreamingSettings, lifecycle=Lifecycle.SINGLETON)
class StreamManager:
    def __init__(self, settings: Optional[StreamingSettings] = None):
        self.settings = settings or get_settings().streaming
        self.logger = get_logger("stream_manager")
        self._client: Optional[BaseStreamClient] = None
        self._callbacks: Dict[str, List[Callable[[StreamMessage], None]]] = {}
        self._consumer_threads: Dict[str, threading.Thread] = {}
        self._running = False
        
        self._initialize_client()
    
    def _initialize_client(self) -> None:
        if self.settings.use_mock:
            self.logger.info("Using mock stream client (development mode)")
            self._client = MockStreamClient(buffer_size=self.settings.mock_buffer_size)
        elif self.settings.broker_type.lower() == "kafka":
            self.logger.info(f"Initializing Kafka stream client: {self.settings.kafka_bootstrap_servers}")
            self._client = KafkaStreamClient(self.settings)
        elif self.settings.broker_type.lower() == "rabbitmq":
            self.logger.info(
                f"Initializing RabbitMQ stream client: "
                f"{self.settings.rabbitmq_host}:{self.settings.rabbitmq_port}"
            )
            self._client = RabbitMQStreamClient(self.settings)
        else:
            self.logger.warning(f"Unknown broker type: {self.settings.broker_type}, using mock")
            self._client = MockStreamClient(buffer_size=self.settings.mock_buffer_size)
        
        if self.settings.enabled and not self.settings.use_mock:
            self.connect()
    
    def connect(self) -> bool:
        if self._client is None:
            return False
        
        self.logger.info("Connecting stream client...")
        success = self._client.connect()
        
        if success:
            self._running = True
            self.logger.info("Stream client connected successfully")
        else:
            self.logger.warning("Stream client connection failed")
        
        return success
    
    def disconnect(self) -> None:
        self._running = False
        
        for topic, thread in self._consumer_threads.items():
            if thread.is_alive():
                self.logger.debug(f"Stopping consumer thread for {topic}")
        
        if self._client:
            self._client.disconnect()
        
        self._callbacks.clear()
        self.logger.info("Stream manager disconnected")
    
    def produce_audio_data(
        self,
        sensor_id: str,
        location: Tuple[float, float],
        audio_data: bytes,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        message = StreamMessage(
            message_type=StreamMessageType.AUDIO_DATA.value,
            sensor_id=sensor_id,
            location=location,
            payload={
                "audio_data_base64": audio_data.hex() if isinstance(audio_data, bytes) else str(audio_data),
                "data_size": len(audio_data) if isinstance(audio_data, (bytes, str)) else 0
            },
            metadata=metadata or {}
        )
        
        return self._produce(self.settings.audio_topic, message)
    
    def produce_weather_data(
        self,
        location: Tuple[float, float],
        temperature: float,
        humidity: float,
        wind_speed: float,
        precipitation: float = 0.0,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        message = StreamMessage(
            message_type=StreamMessageType.WEATHER_DATA.value,
            sensor_id="weather_sensor",
            location=location,
            payload={
                "temperature": temperature,
                "humidity": humidity,
                "wind_speed": wind_speed,
                "precipitation": precipitation
            },
            metadata=metadata or {}
        )
        
        return self._produce(self.settings.weather_topic, message)
    
    def produce_people_flow_data(
        self,
        location: Tuple[float, float],
        pedestrian_count: int,
        vehicle_count: int,
        congestion_level: float,
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        message = StreamMessage(
            message_type=StreamMessageType.PEOPLE_FLOW.value,
            sensor_id="flow_sensor",
            location=location,
            payload={
                "pedestrian_count": pedestrian_count,
                "vehicle_count": vehicle_count,
                "congestion_level": congestion_level
            },
            metadata=metadata or {}
        )
        
        return self._produce(self.settings.people_flow_topic, message)
    
    def produce_prediction_result(
        self,
        sensor_id: str,
        location: Tuple[float, float],
        prediction_data: Dict[str, Any],
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        message = StreamMessage(
            message_type=StreamMessageType.PREDICTION.value,
            sensor_id=sensor_id,
            location=location,
            payload=prediction_data,
            metadata=metadata or {}
        )
        
        return self._produce(self.settings.prediction_topic, message)
    
    def produce_notification(
        self,
        notification_type: str,
        location: Tuple[float, float],
        message_content: str,
        severity: str = "info",
        metadata: Optional[Dict[str, Any]] = None
    ) -> bool:
        message = StreamMessage(
            message_type=StreamMessageType.NOTIFICATION.value,
            sensor_id=f"notification_{notification_type}",
            location=location,
            payload={
                "message": message_content,
                "severity": severity
            },
            metadata=metadata or {}
        )
        
        return self._produce(self.settings.notification_topic, message)
    
    def _produce(self, topic: str, message: StreamMessage) -> bool:
        if self._client is None:
            return False
        
        if not self._client.is_connected():
            if not self.connect():
                self.logger.warning(f"Cannot produce message: client not connected")
                return False
        
        trace_key = performance_logger.start("stream_produce")
        
        success = self._client.produce(topic, message)
        
        performance_logger.end(
            trace_key,
            success=success,
            extra={
                "topic": topic,
                "message_id": message.message_id,
                "message_type": message.message_type
            }
        )
        
        return success
    
    def consume(self, topic: str, timeout_ms: int = 1000) -> Optional[StreamMessage]:
        if self._client is None:
            return None
        
        return self._client.consume(topic, timeout_ms)
    
    def consume_batch(
        self,
        topic: str,
        max_count: int = 100,
        timeout_ms: int = 1000
    ) -> List[StreamMessage]:
        if self._client is None:
            return []
        
        return self._client.consume_batch(topic, max_count, timeout_ms)
    
    def subscribe(
        self,
        topic: str,
        callback: Callable[[StreamMessage], None]
    ) -> None:
        if topic not in self._callbacks:
            self._callbacks[topic] = []
        
        self._callbacks[topic].append(callback)
        self.logger.info(f"Subscribed callback to topic: {topic}")
        
        if topic not in self._consumer_threads:
            self._start_consumer_thread(topic)
    
    def _start_consumer_thread(self, topic: str) -> None:
        def consumer_loop():
            while self._running:
                try:
                    messages = self._client.consume_batch(topic, max_count=10, timeout_ms=1000)
                    
                    for message in messages:
                        callbacks = self._callbacks.get(topic, [])
                        for callback in callbacks:
                            try:
                                callback(message)
                            except Exception as e:
                                self.logger.error(f"Error in callback for {topic}: {str(e)}")
                                
                except Exception as e:
                    self.logger.error(f"Error in consumer loop for {topic}: {str(e)}")
                    time.sleep(1)
        
        thread = threading.Thread(target=consumer_loop, daemon=True, name=f"stream-consumer-{topic}")
        self._consumer_threads[topic] = thread
        thread.start()
        
        self.logger.info(f"Started consumer thread for topic: {topic}")
    
    def get_status(self) -> Dict[str, Any]:
        if self._client is None:
            return {"status": "not_initialized"}
        
        return {
            "status": self._client.get_status().value,
            "is_connected": self._client.is_connected(),
            "broker_type": self.settings.broker_type,
            "use_mock": self.settings.use_mock,
            "subscribed_topics": list(self._callbacks.keys()),
            "topics": {
                "audio": self.settings.audio_topic,
                "weather": self.settings.weather_topic,
                "people_flow": self.settings.people_flow_topic,
                "prediction": self.settings.prediction_topic,
                "notification": self.settings.notification_topic
            }
        }
    
    @contextmanager
    def session(self):
        try:
            self.connect()
            yield self
        finally:
            self.disconnect()


def get_stream_manager() -> StreamManager:
    from src.core.container import get_container
    container = get_container()
    return container.resolve(StreamManager)
