# Contributing to Meghalaya Land Dispute Risk Prediction System

We welcome contributions to the Meghalaya Land Dispute Risk Prediction System! This document provides guidelines for contributors.

## Getting Started

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Add tests for new functionality
5. Ensure all tests pass
6. Submit a pull request

## Development Setup

1. Clone your fork:
```bash
git clone https://github.com/LalwaniPalash/meghalaya-land-dispute-risk-prediction-system.git
cd meghalaya-land-dispute-risk-prediction-system
```

2. Set up virtual environment:
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
pip install -r requirements-dev.txt  # For development dependencies
```

## Code Style

We follow PEP 8 for Python code. Use the following tools to ensure compliance:

```bash
black src/ tests/
isort src/ tests/
flake8 src/ tests/
mypy src/
```

## Testing

Before submitting a pull request, ensure:

1. All tests pass:
```bash
pytest tests/
```

2. Test coverage is maintained:
```bash
pytest --cov=src tests/
```

## Types of Contributions

We welcome the following types of contributions:

- **Bug fixes**: Fixing issues in existing code
- **New features**: Adding new functionality
- **Documentation**: Improving documentation
- **Tests**: Adding or improving tests
- **Performance**: Optimizing code performance

## Submitting Changes

1. Update the README.md with details of changes if applicable
2. Update the CHANGELOG.md if applicable
3. Ensure your PR description clearly describes the problem and solution
4. Link to any relevant issues

## Code Review Process

1. All submissions require review
2. Maintainers may request changes
3. PRs should have at least one approval before merging

## Community

- Be respectful and inclusive
- Help others in issues and discussions
- Follow the code of conduct

## Questions?

Feel free to open an issue for any questions about contributing.