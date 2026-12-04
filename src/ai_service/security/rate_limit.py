import time

from redis.asyncio import Redis


async def allow_request(
    redis: Redis, *, bucket: str, key: str, limit: int, window_s: int = 60
) -> bool:
    """Fixed-window counter in Redis. One INCR + EXPIRE per request, atomic via MULTI.

    Good enough for per-user chat limits; swap for a token bucket (Lua) if you need
    smooth bursts.
    """
    window = int(time.time() // window_s)
    redis_key = f"rl:{bucket}:{key}:{window}"
    async with redis.pipeline(transaction=True) as pipe:
        pipe.incr(redis_key)
        pipe.expire(redis_key, window_s + 5)
        count, _ = await pipe.execute()
    return int(count) <= limit
