variable "subscription_id" {
  description = "Azure subscription ID. Leave null to use ARM_SUBSCRIPTION_ID."
  type        = string
  default     = null
}

variable "resource_group_name" {
  description = "Name of the resource group that holds every resource."
  type        = string
  default     = "ecosort-mlops-rg"
}

variable "location" {
  description = "Azure region. Student subscriptions may restrict the allowed regions."
  type        = string
  default     = "francecentral"
}

variable "prefix" {
  description = "Prefix of the resource names."
  type        = string
  default     = "ecosort"
}

variable "vm_size" {
  description = "VM size. Standard_B2ms: 2 vCPU, 8 GB RAM."
  type        = string
  default     = "Standard_B2ms"
}

variable "os_disk_size_gb" {
  description = "OS disk size in GB. The Ubuntu image requires at least 30."
  type        = number
  default     = 30

  validation {
    condition     = var.os_disk_size_gb >= 30
    error_message = "The OS disk must be at least 30 GB."
  }
}

variable "admin_username" {
  description = "Linux administrator, also used by the CD pipeline."
  type        = string
  default     = "azureuser"
}

variable "ssh_public_key_path" {
  description = "Path of the SSH public key installed on the VM."
  type        = string
  default     = "~/.ssh/ecosort_azure.pub"
}

variable "ssh_allowed_cidr" {
  description = "Source allowed on port 22. GitHub-hosted runners have no fixed IP: restricting it blocks the CD pipeline."
  type        = string
  default     = "0.0.0.0/0"

  validation {
    condition     = can(cidrhost(var.ssh_allowed_cidr, 0))
    error_message = "ssh_allowed_cidr must be a CIDR block, for example 203.0.113.10/32."
  }
}

variable "k3s_api_allowed_cidr" {
  description = "Source allowed on port 6443 (k3s API). Null keeps the port closed."
  type        = string
  default     = null

  validation {
    condition     = var.k3s_api_allowed_cidr == null || can(cidrhost(var.k3s_api_allowed_cidr, 0))
    error_message = "k3s_api_allowed_cidr must be null or a CIDR block, for example 203.0.113.10/32."
  }
}

variable "k3s_version" {
  description = "k3s release to install. Changing it recreates the VM and erases its data."
  type        = string
  default     = "v1.37.4+k3s1"
}

variable "k3s_install_commit" {
  description = "Commit of k3s-io/k3s that provides install.sh. The default is the commit of tag v1.37.4+k3s1."
  type        = string
  default     = "7543011913203918f19d4049d8cc58ab42d67605"

  validation {
    condition     = can(regex("^[0-9a-f]{40}$", var.k3s_install_commit))
    error_message = "k3s_install_commit must be a full 40-character commit SHA."
  }
}

variable "k3s_install_sha256" {
  description = "SHA-256 of install.sh at k3s_install_commit. Update both together."
  type        = string
  default     = "ed01f89fd977bf20ac1516bbebf8370bf3ddbaa55dac8aba610956a4c78cc00b"

  validation {
    condition     = can(regex("^[0-9a-f]{64}$", var.k3s_install_sha256))
    error_message = "k3s_install_sha256 must be a 64-character hexadecimal digest."
  }
}

variable "auto_shutdown_enabled" {
  description = "Stop and deallocate the VM every day to save credits."
  type        = bool
  default     = true
}

variable "auto_shutdown_time" {
  description = "Daily shutdown time, HHMM."
  type        = string
  default     = "2200"

  validation {
    condition     = can(regex("^([01][0-9]|2[0-3])[0-5][0-9]$", var.auto_shutdown_time))
    error_message = "auto_shutdown_time must use the HHMM format, for example 2200."
  }
}

variable "auto_shutdown_timezone" {
  description = "Windows time zone name. Romance Standard Time is Europe/Paris."
  type        = string
  default     = "Romance Standard Time"
}

variable "tags" {
  description = "Tags applied to every resource."
  type        = map(string)
  default = {
    project    = "ecosort-mlops"
    managed_by = "terraform"
  }
}
