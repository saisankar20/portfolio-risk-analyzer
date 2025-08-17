# portfolio-risk-analyzer/setup.py
from setuptools import find_packages, setup

setup(
    name="portfolio-risk-analyzer",
    version="0.1.0",
    description="Portfolio Risk Analytics Dashboard (Streamlit + SQLite + yfinance)",
    author="Your Name",
    packages=find_packages(exclude=("tests",)),
    include_package_data=True,
    install_requires=[
        "pandas==2.2.2",
        "numpy==1.26.4",
        "yfinance==0.2.40",
        "plotly==5.22.0",
        "streamlit==1.37.1",
        "scipy==1.13.1",
        "python-dotenv==1.0.1",
    ],
    python_requires=">=3.10",
)
