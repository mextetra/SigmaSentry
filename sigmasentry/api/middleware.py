"""
sigmasentry/api/middleware.py
-----------------------------
Audit logging and auth middleware for the API gateway.
"""

import logging
import time
from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

logger = logging.getLogger("sigmasentry.api.audit")

class AuditLoggingMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        start_time = time.perf_counter()
        
        # In a real enterprise setup, extract user/tenant ID from auth headers here
        client_ip = request.client.host if request.client else "unknown"
        method = request.method
        url = str(request.url.path)
        
        # Process the request
        response = await call_next(request)
        
        process_time = time.perf_counter() - start_time
        status_code = response.status_code
        
        # Log the audit trail
        logger.info(
            f"AUDIT | IP: {client_ip} | Method: {method} | URL: {url} | "
            f"Status: {status_code} | Time: {process_time:.4f}s"
        )
        
        return response
