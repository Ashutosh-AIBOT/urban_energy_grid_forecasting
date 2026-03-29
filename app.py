import os

from dashboard_core import ProjectConfig, run_project_app


import utils.transport
import utils.session
CONFIG = ProjectConfig(
    key="Project 10",
    title="Urban Energy Grid Forecasting",
    subtitle="City-scale demand forecasting and grid intelligence",
    icon="⚡",
    domain="Energy analytics and smart grids",
    objective="Forecast urban energy demand patterns for stable and efficient grid operation.",
    business_value="Enables better load planning, cost optimization, and resilient grid management.",
    prediction_label="Energy Demand",
    highlights=[
        "Combines regression and time-series benchmarking for robust demand forecasting.",
        "Supports utility planning with practical prediction workflows and metrics visibility.",
        "Converts forecasting outputs into operationally meaningful decision support.",
        "Presents strong portfolio storytelling with clear artifacts and visual analytics.",
        "Demonstrates industry relevance in a high-impact smart infrastructure domain.",
    ],
)


run_project_app(CONFIG, os.path.dirname(__file__))
