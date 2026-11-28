"""turns.search_results: search_arxiv cards of a turn, for the frontend only

Revision ID: f4b8d2e61a93
Revises: d5f2a9c71e30
Create Date: 2026-11-28 12:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


revision: str = 'f4b8d2e61a93'
down_revision: Union[str, Sequence[str], None] = 'd5f2a9c71e30'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    # 这一轮 search_arxiv 搜到的论文（前端显示的卡片），重新打开对话时还能显示。
    # 只给前端用：拼上下文、写摘要都不读这一列。没有联网搜索的轮次是 NULL，以前的轮次也都是 NULL
    op.execute("ALTER TABLE turns ADD COLUMN search_results JSONB")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("ALTER TABLE turns DROP COLUMN search_results")
