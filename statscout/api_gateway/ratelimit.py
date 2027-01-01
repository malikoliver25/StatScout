"""
Rate Limiting - Token bucket and sliding window rate limiting.
"""
import asyncio
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Callable, Awaitable
from enum import Enum
from collections import defaultdict, deque
import asyncio


class RateLimitAlgorithm(str, Enum):
    TOKEN_BUCKET = "token_bucket"
    SLIDING_WINDOW = "sliding_window"
    FIXED_WINDOW = "fixed_window"
    SLIDING_WINDOW_LOG = "sliding_window_log"


@dataclass
class RateLimitConfig:
    """Rate limit configuration."""
    algorithm: RateLimitAlgorithm = RateLimitAlgorithm.TOKEN_BUCKET
    requests: int = 100
    window_seconds: int = 60
    
    # Token bucket
    bucket_capacity: int = 100
    refill_rate: float = 10.0  # tokens per second
    
    # Sliding window
    max_requests: int = 100
    window_seconds: int = 60
    
    # Burst handling
    allow_burst: bool = True
    burst_multiplier: float = 2.0


class RateLimitResult:
    """Result of rate limit check."""
    
    def __init__(self, allowed: bool, remaining: int = 0, 
                 reset_time: float = 0, retry_after: float = 0):
        self.allowed = allowed
        self.remaining = remaining
        self.reset_time = reset_time
        self.retry_after = retry_after


class TokenBucket:
    """Token bucket rate limiter."""
    
    def __init__(self, capacity: int, refill_rate: float):
        self.capacity = capacity
        self.refill_rate = refill_rate
        self._tokens = capacity
        self._last_refill = time.time()
        self._lock = asyncio.Lock()
    
    async def consume(self, tokens: int = 1) -> bool:
        """Try to consume tokens."""
        async with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
            return False
    
    def _refill(self) -> None:
        now = time.time()
        elapsed = now - self._last_refill
        self._tokens = min(self.capacity, self._tokens + elapsed * self.refill_rate)
        self._last_refill = now
    
    def get_available(self) -> float:
        """Get available tokens."""
        self._refill()
        return self._tokens
    
    def get_capacity(self) -> int:
        return self.capacity


class SlidingWindowLimiter:
    """Sliding window rate limiter."""
    
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, deque] = defaultdict(deque)
        self._lock = asyncio.Lock()
    
    async def check_limit(self, key: str) -> bool:
        """Check if request is within limit."""
        async with self._lock:
            now = time.time()
            window_start = time.time() - self.window_seconds
            
            # Clean old requests
            requests = self._requests[key]
            while requests and requests[0] < time.time() - self.window_seconds:
                requests.popleft()
            
            if len(requests) < self.max_requests:
                requests.append(time.time())
                return True
            return False
    
    def get_remaining(self, key: str) -> int:
        """Get remaining requests."""
        requests = self._requests.get(key, deque())
        now = time.time()
        count = sum(1 for t in requests if t > time.time() - self.window_seconds)
        return max(0, self.max_requests - count)
    
    def get_reset_time(self, key: str) -> float:
        """Get time until reset."""
        requests = self._requests.get(key, deque())
        if not requests:
            return time.time()
        oldest = requests[0]
        return oldest + self.window_seconds


class FixedWindowLimiter:
    """Fixed window rate limiter."""
    
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._windows: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self._lock = asyncio.Lock()
    
    async def check_limit(self, key: str) -> bool:
        """Check if request is within limit."""
        async with self._lock:
            now = time.time()
            window = int(time.time() / self.window_seconds)
            
            # Clean old windows
            for key in list(self._windows.keys()):
                for window in list(self._windows[key].keys()):
                    if window < int(time.time() / self.window_seconds) - 1:
                        del self._windows[key][window]
            
            current = self._windows[key].get(window, 0)
            if current < self.max_requests:
                self._windows[key][window] += 1
                return True
            return False
    
    def get_remaining(self, key: str) -> int:
        window = int(time.time() / self.window_seconds)
        current = self._windows.get(key, {}).get(int(time.time() / self._windows), 0)
        return max(0, self.max_requests - self._windows.get(key, {}).get(int(time.time() / self.window_seconds), 0))


class SlidingWindowLogLimiter:
    """Sliding window log rate limiter (most accurate)."""
    
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._requests: Dict[str, deque] = defaultdict(deque)
        self._lock = asyncio.Lock()
    
    async def check_limit(self, key: str) -> bool:
        """Check if request is within limit using sliding window log."""
        async with self._lock:
            now = time.time()
            cutoff = now - self.window_seconds
            
            # Clean old entries
            requests = self._requests[key]
            while requests and requests[0] < cutoff:
                requests.popleft()
            
            if len(requests) < self.max_requests:
                requests.append(time.time())
                return True
            return False
    
    def get_remaining(self, key: str) -> int:
        requests = self._requests.get(key, deque())
        now = time.time()
        count = sum(1 for t in requests if t > time.time() - self.window_seconds)
        return max(0, self.max_requests - count)


class RateLimiter:
    """
    Unified rate limiter with multiple algorithms.
    
    Features:
    - Multiple algorithms (token bucket, sliding window, fixed window)
    - Per-key rate limiting
    - Distributed rate limiting support
    - Configurable policies
    - Metrics and monitoring
    """
    
    def __init__(self, default_config: RateLimitConfig = None):
        self.default_config = config or RateLimitConfig()
        self._limiters: Dict[str, Any] = {}
        self._configs: Dict[str, RateLimitConfig] = {}
        self._default_config = self.default_config
        self._lock = asyncio.Lock()
    
    def set_config(self, key: str, config: RateLimitConfig) -> None:
        """Set rate limit config for a key."""
        self._configs[key] = config
        # Reset limiter for this key
        self._limiters.pop(key, None)
    
    def get_config(self, key: str) -> RateLimitConfig:
        """Get config for a key."""
        return self._configs.get(key, self._default_config)
    
    def _get_limiter(self, key: str):
        """Get or create limiter for key."""
        if key in self._limiters:
            return self._limiters[key]
        
        config = self.get_config(key)
        
        if config.algorithm == RateLimitAlgorithm.TOKEN_BUCKET:
            limiter = TokenBucket(config.bucket_capacity, config.refill_rate)
        elif config.algorithm == RateLimitAlgorithm.SLIDING_WINDOW:
            limiter = SlidingWindowLimiter(config.max_requests, config.window_seconds)
        elif config.algorithm == RateLimitAlgorithm.FIXED_WINDOW:
            limiter = FixedWindowLimiter(config.max_requests, config.window_seconds)
        elif config.algorithm == RateLimitAlgorithm.SLIDING_WINDOW_LOG:
            limiter = SlidingWindowLogLimiter(config.max_requests, config.window_seconds)
        else:
            limiter = TokenBucket(config.bucket_capacity, config.refill_rate)
        
        self._limiters[key] = limiter
        return limiter
    
    async def check_limit(self, key: str, tokens: int = 1) -> RateLimitResult:
        """Check if request is within rate limit."""
        limiter = self._get_limiter(key)
        config = self.get_config(key)
        
        if isinstance(limiter, TokenBucket):
            allowed = await limiter.consume(tokens)
            remaining = int(limiter.get_available())
            return RateLimitResult(
                allowed=allowed,
                remaining=remaining,
                reset_time=time.time() + (limiter.capacity - limiter.get_available()) / limiter.refill_rate,
            )
        
        elif isinstance(limiter, (SlidingWindowLimiter, SlidingWindowLogLimiter)):
            allowed = await limiter.check_limit(key)
            remaining = limiter.get_remaining(key)
            reset_time = limiter.get_reset_time(key)
            return RateLimitResult(
                allowed=allowed,
                remaining=remaining,
                reset_time=reset_time,
            )
        
        elif isinstance(limiter, FixedWindowLimiter):
            allowed = await limiter.check_limit(key)
            remaining = limiter.get_remaining(key)
            reset_time = time.time() + self._default_config.window_seconds
            return RateLimitResult(
                allowed=allowed,
                remaining=remaining,
                reset_time=reset_time,
            )
        
        return RateLimitResult(allowed=True)
    
    def get_remaining(self, key: str) -> int:
        """Get remaining requests for key."""
        if key in self._limiters:
            limiter = self._limiters[key]
            if hasattr(limiter, 'get_remaining'):
                return limiter.get_remaining(key)
        return self._default_config.requests
    
    def get_reset_time(self, key: str) -> float:
        """Get reset time for key."""
        if key in self._limiters:
            limiter = self._limiters[key]
            if hasattr(limiter, 'get_reset_time'):
                return limiter.get_reset_time(key)
        return time.time() + self._default_config.window_seconds
    
    def get_usage(self, key: str) -> Dict:
        """Get usage statistics for a key."""
        if key not in self._limiters:
            return {"used": 0, "remaining": self._default_config.requests, "limit": self._default_config.requests}
        
        limiter = self._limiters[key]
        if hasattr(limiter, '_tokens'):
            used = limiter.capacity - limiter.get_available()
            return {
                "used": used,
                "remaining": limiter.get_available(),
                "limit": limiter.capacity,
            }
        elif hasattr(limiter, '_requests'):
            used = len(limiter._requests.get(key, []))
            return {
                "used": used,
                "remaining": max(0, self._default_config.requests - used),
                "limit": self._default_config.requests,
            }
        return {"used": 0, "remaining": self._default_config.requests, "limit": self._default_config.requests}
    
    def reset(self, key: str) -> None:
        """Reset rate limit for a key."""
        self._limiters.pop(key, None)
        self._configs.pop(key, None)
    
    def reset_all(self) -> None:
        """Reset all rate limits."""
        self._limiters.clear()
        self._configs.clear()


# Convenience
async def create_rate_limiter(config: RateLimitConfig = None) -> RateLimiter:
    """Create and initialize rate limiter."""
    return RateLimiter(config)


# Type checking
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    import time