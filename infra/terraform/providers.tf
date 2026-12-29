terraform {
  required_version = ">= 1.9"

  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 4.0"
    }
  }
}

provider "azurerm" {
  # When null, the provider reads ARM_SUBSCRIPTION_ID.
  subscription_id = var.subscription_id

  # Registers only what is needed: student subscriptions can be slow or restricted here.
  resource_provider_registrations = "core"
  resource_providers_to_register  = ["Microsoft.DevTestLab"]

  features {}
}
