import yaml

def main():
    yaml_file = 'config.yaml'
    
    # Load YAML
    with open(yaml_file, 'r') as f:
        config = yaml.safe_load(f)
    
    server_params = config.get('server', {})
    
    # Construct server CLI string
    server_cmd = ['uvicorn', 'main:app']
    for key, value in server_params.items():
        if key in ['host', 'port'] and value is not None:
            flag = f'--{key}'
            server_cmd.extend([flag, str(value)])
    server_cmd.extend(['--workers', '2'])
    server_cmd_str = ' '.join(server_cmd)
    
    # Print the commands
    print("Server Command (run this in one terminal):")
    print(server_cmd_str)

if __name__ == "__main__":
    main()