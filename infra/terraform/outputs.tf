output "vm_public_ip" {
  description = "Static public IP. Value of the AZURE_VM_HOST GitHub secret."
  value       = azurerm_public_ip.main.ip_address
}

output "ssh_command" {
  description = "SSH command, using the private key that matches ssh_public_key_path."
  value       = "ssh -i ${trimsuffix(var.ssh_public_key_path, ".pub")} ${var.admin_username}@${azurerm_public_ip.main.ip_address}"
}

output "ui_url" {
  description = "Streamlit UI."
  value       = "http://${azurerm_public_ip.main.ip_address}/"
}

output "api_health_url" {
  description = "API health endpoint."
  value       = "http://${azurerm_public_ip.main.ip_address}/api/health"
}

# Used by the az vm start and az vm deallocate commands of infra/DEPLOY.md.
output "resource_group_name" {
  description = "Resource group of the VM."
  value       = azurerm_resource_group.main.name
}

output "vm_name" {
  description = "Name of the VM."
  value       = azurerm_linux_virtual_machine.main.name
}
