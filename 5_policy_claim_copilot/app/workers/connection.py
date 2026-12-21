"""
Redis & Python RQ Connection Setup
----------------------------------
Provides RQ queue helpers, job enqueue wrappers, and job status polling.
"""

from typing import Any, Dict, Optional
import redis
from rq import Queue
from rq.exceptions import NoSuchJobError
from rq.job import Job

from app.config import settings


def get_rq_redis_connection() -> redis.Redis:
    """
    Returns a binary Redis client for RQ.
    Note: RQ stores pickled job payloads as raw bytes, so `decode_responses`
    must remain False (unlike general string caching clients).
    """
    return redis.from_url(settings.REDIS_URL, decode_responses=False)


def get_queue(name: str = "default") -> Queue:
    """Returns an RQ Queue bound to the configured Redis instance."""
    return Queue(name=name, connection=get_rq_redis_connection())


def enqueue_policy_indexing(file_path: str, queue_name: str = "default") -> str:
    """Enqueues a background policy indexing job and returns the RQ job ID."""
    from app.workers.tasks import index_policy_task

    queue = get_queue(queue_name)
    job = queue.enqueue(index_policy_task, file_path, job_timeout=300)
    return job.id


def enqueue_copilot_turn(
    thread_id: str,
    user_message: str,
    image_path: Optional[str] = None,
    user_context: Optional[str] = None,
    submission_date: Optional[str] = None,
    queue_name: str = "default",
) -> str:
    """Enqueues a background LangGraph agent turn and returns the RQ job ID."""
    from app.workers.tasks import run_copilot_task

    queue = get_queue(queue_name)
    job = queue.enqueue(
        run_copilot_task,
        thread_id=thread_id,
        user_message=user_message,
        image_path=image_path,
        user_context=user_context,
        submission_date=submission_date,
        job_timeout=300,
    )
    return job.id


def get_job_status(job_id: str) -> Dict[str, Any]:
    """
    Polls RQ in Redis for a job's current status, result, or failure details.
    """
    conn = get_rq_redis_connection()
    try:
        job = Job.fetch(job_id, connection=conn)
    except NoSuchJobError:
        return {
            "job_id": job_id,
            "status": "not_found",
            "result": None,
            "error": f"Job '{job_id}' was not found in Redis.",
        }

    status = job.get_status(refresh=True)
    error_info = None
    if status == "failed" and job.exc_info:
        lines = [line for line in job.exc_info.strip().splitlines() if line.strip()]
        error_info = lines[-1] if lines else "Job failed without traceback."

    return {
        "job_id": job.id,
        "status": str(status),
        "result": job.result if status == "finished" else None,
        "error": error_info,
    }
