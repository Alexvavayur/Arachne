def show_report(features):
    print("\nAnalys results")

    if not features:
        print("The analys groups have not founded")
        return

    for number, group in enumerate(features, start=1):
        print(f"\nGroup {number}")
        print("-" * 67)

        for name, value in group.items():
            if isinstance(value, float):
                value = round(value, 3)
            print(f"{name}: {value}")

    print("\n=== Processing complete ===")
