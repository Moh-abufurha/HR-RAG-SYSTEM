from pathlib import Path
import ast


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"


def get_imports(file_path: Path):
    """
    Return imported local module names from a Python file.
    """

    try:
        source = file_path.read_text(
            encoding="utf-8"
        )

        tree = ast.parse(source)

    except Exception as e:
        return {
            "error": str(e),
            "imports": []
        }

    imports = []

    for node in ast.walk(tree):

        # import something
        if isinstance(node, ast.Import):

            for alias in node.names:
                imports.append(
                    alias.name
                )

        # from something import ...
        elif isinstance(node, ast.ImportFrom):

            if node.module:
                imports.append(
                    node.module
                )

    return {
        "error": None,
        "imports": imports
    }


def main():

    print("=" * 100)
    print("LOCAL DEPENDENCY CHECK")
    print("=" * 100)

    python_files = sorted(
        SRC_DIR.glob("*.py")
    )

    local_modules = {
        file.stem
        for file in python_files
    }

    dependencies = {}

    for file_path in python_files:

        result = get_imports(
            file_path
        )

        if result["error"]:

            print(
                f"ERROR reading "
                f"{file_path.name}: "
                f"{result['error']}"
            )

            continue

        local_imports = []

        for module in result[
            "imports"
        ]:

            # Example:
            # acme_section_extractor
            # or package.module
            root_module = (
                module.split(".")[0]
            )

            if (
                root_module
                in local_modules
            ):

                local_imports.append(
                    root_module
                )

        dependencies[
            file_path.name
        ] = sorted(
            set(local_imports)
        )

    print()

    for filename, imports in (
        dependencies.items()
    ):

        print("-" * 100)
        print(filename)

        if imports:

            for module in imports:

                print(
                    f"  -> {module}.py"
                )

        else:

            print(
                "  -> No local dependencies"
            )

    print()
    print("=" * 100)
    print(
        "FILES USED BY OTHER FILES"
    )
    print("=" * 100)

    reverse_dependencies = {
        module: []
        for module
        in local_modules
    }

    for filename, imports in (
        dependencies.items()
    ):

        for module in imports:

            reverse_dependencies[
                module
            ].append(
                filename
            )

    for module in sorted(
        reverse_dependencies
    ):

        users = (
            reverse_dependencies[
                module
            ]
        )

        if not users:
            continue

        print()

        print(
            f"{module}.py"
        )

        for user in users:

            print(
                f"  used by -> {user}"
            )


if __name__ == "__main__":
    main()