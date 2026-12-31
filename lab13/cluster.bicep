// ---- Parameters: the "blanks" you can fill in at deploy time --------------
// Each has a default, so you only pass values you want to change.
@description('Name of your existing Azure ML workspace')
param workspaceName string = 'ai300-lab'

@description('Name for the new compute cluster')
param clusterName string = 'cpu-cluster-bicep'

@description('Where to create it: defaults to the resource group\'s region (West US 3)')
param location string = resourceGroup().location

@description('VM size for each node')
param vmSize string = 'Standard_DS2_v2'

@description('Most machines the cluster can scale up to')
param maxNodes int = 1

// ---- Point at the workspace that already exists ----------------------------
// 'existing' means: don't create this, just look it up so we can attach to it.
resource workspace 'Microsoft.MachineLearningServices/workspaces@2024-04-01' existing = {
  name: workspaceName
}

// ---- The resource we DO want to create: a compute cluster -------------------
resource cluster 'Microsoft.MachineLearningServices/workspaces/computes@2024-04-01' = {
  parent: workspace                       // It belongs inside the workspace above
  name: clusterName
  location: location
  properties: {
    computeType: 'AmlCompute'             // AmlCompute = a compute cluster
    properties: {
      vmSize: vmSize
      vmPriority: 'Dedicated'             // Dedicated = always available (vs. cheaper 'LowPriority')
      scaleSettings: {
        minNodeCount: 0                   // Scale to zero = free when idle
        maxNodeCount: maxNodes
        nodeIdleTimeBeforeScaleDown: 'PT2M'   // ISO 8601 duration: 2 minutes
      }
    }
  }
}

// ---- Outputs: values reported back after deploying ---------------------------
output clusterId string = cluster.id
