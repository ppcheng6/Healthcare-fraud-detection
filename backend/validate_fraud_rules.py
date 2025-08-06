
import yaml
import jsonschema
import sys

def validate_yaml(schema_path, data_path):
    
    """
    Validates a YAML data file against a YAML-based JSON Schema.

    Parameters:
    ----------
    schema_path : str
        Path to the YAML schema file that defines the expected structure.
    data_path : str
        Path to the YAML data file that needs validation.

    Returns:
    -------
    None
        Prints validation result to the console:
            - ✅ if the data is valid
            - ❌ with the validation error message if invalid
            - ⚠️ with any general exceptions (e.g., file not found, YAML parsing issues)

    Usage Example:
    --------------
    >>> validate_yaml("fraud_check_schema.yaml", "rules.yaml")

    Notes:
    ------
    - Requires the `pyyaml` and `jsonschema` packages.
    - This function is used for structural validation, not content accuracy or business logic.
    """    
    
    try:
        with open(schema_path, 'r', encoding='utf-8') as f:
            schema = yaml.safe_load(f)
        with open(data_path, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        jsonschema.validate(instance=data, schema=schema)
        print("✅ Validation passed: Your YAML data conforms to the schema.")
    except jsonschema.exceptions.ValidationError as ve:
        print(f"❌ Validation failed: {ve.message}")
    except Exception as e:
        print(f"⚠️ Error: {str(e)}")

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: python validate_fraud_rules.py <schema_file.yaml> <data_file.yaml>")
    else:
        schema_file = sys.argv[1]
        data_file = sys.argv[2]
        validate_yaml(schema_file, data_file)

# Usage: python validate_fraud_rules.py fraud_check_schema.yaml rules.yaml