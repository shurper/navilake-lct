from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel

from ...application.dto import OptimizationInput, OptimizationOutput
from ...application.errors import TaskFailedError, TaskNotFoundError, TaskNotReadyError
from ...application.use_cases.get_task_result import GetTaskResultUseCase
from ...application.use_cases.get_task_status import GetTaskStatusUseCase
from ...application.use_cases.schedule_optimization import ScheduleOptimizationJobUseCase
from ..dependencies import (
    get_result_use_case,
    get_schedule_use_case,
    get_status_use_case,
)

router = APIRouter()


class NewTaskResponse(BaseModel):
    taskid: UUID


class StatusResponse(BaseModel):
    status: str


@router.post("/new", response_model=NewTaskResponse)
def new_task(
    payload: OptimizationInput,
    use_case: ScheduleOptimizationJobUseCase = Depends(get_schedule_use_case),
) -> NewTaskResponse:
    task_id = use_case.execute(payload)
    return NewTaskResponse(taskid=task_id)


@router.get("/status", response_model=StatusResponse)
def status(
    task_id: UUID = Query(..., alias="task_id"),
    use_case: GetTaskStatusUseCase = Depends(get_status_use_case),
) -> StatusResponse:
    status = use_case.execute(task_id)
    return StatusResponse(status=status.value)


@router.get("/getresult", response_model=OptimizationOutput)
def getresult(
    task_id: UUID = Query(..., alias="task_id"),
    use_case: GetTaskResultUseCase = Depends(get_result_use_case),
) -> OptimizationOutput:
    try:
        return use_case.execute(task_id)
    except TaskNotReadyError as exc:
        raise HTTPException(status_code=409, detail="Task is not finished yet") from exc
    except TaskFailedError as exc:
        raise HTTPException(status_code=500, detail="Task failed") from exc
    except TaskNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Task not found") from exc
