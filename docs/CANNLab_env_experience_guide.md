# Getting Started with the CANNLab Cloud Development Platform

---

## 1. About CANNLab

CANNLab is the CANN community's cloud development platform. It provides ready-to-use cloud developer workspaces with NPU compute for CANN operator development, model training and inference, and AI application development.

Open [CANNLab from the CANN open-source organization on GitCode](https://gitcode.com/org/cann/cannlab) to request compute as needed and connect through WebIDE or a local Visual Studio Code installation. The CANN toolchain runs in the cloud environment.

---

## 2. Run cann-learning-hub Tutorials in CANNLab

### 2.1 Prerequisites

**Register a GitCode account**

1. Visit the [GitCode website](https://gitcode.com).
2. Select **Register** (注册) in the upper-right corner.
3. Choose a registration method: phone number, email, or WeChat.
4. Follow the prompts to finish registration.

**Access CANNLab**

- For browser-based development, such as Code Server, install Chrome in advance.
- For development from a local IDE, such as VS Code or a JetBrains IDE, the guide recommends installing VS Code.

### 2.2 Procedure

#### 2.2.1 Create an Environment

1. Open the CANN open-source organization at https://gitcode.com/cann.
2. Select **CANNLab** in the navigation bar.

<img src="./images/CANNLab_env_experience_guide/png1.png">

3. Select **My Environments** (我的环境) in the left navigation, then **New Environment** (新建环境) to create an NPU environment.

<img src="./images/CANNLab_env_experience_guide/png2.png">

Choose an A2 or A3 environment, image template, and NPU specification based on the course requirements. For example, use the following settings for the ascendc_operator_development course:

- **Environment name**: Choose a name.
- **Processor type**: Ascend NPU.
- **Template**: `cann_9.0.0_py3.11-A2-arm`.
- **Specification**: `1*NPU 910B3 16vCPUs 32GiB`.
- **Preloaded repository**
	- **Repository**: `CANN/cann-learning-hub`
	- **Branch**: `master`

<img src="./images/CANNLab_env_experience_guide/png3.png">
<img src="./images/CANNLab_env_experience_guide/png4.png">


> Note: Requirements vary by course. Use the specifications under **Online Environment** in the course's `README.md` to avoid configuration errors.

The NPU environment starts automatically after creation. From **My Environments**, you can start, stop, connect to, or delete the environment, or upgrade its CANN packages.
> Note: If startup reports insufficient resources, try again later when fewer users are active.

<img src="./images/CANNLab_env_experience_guide/png5.png">

#### 2.2.2 Use the Environment

<img src="./images/CANNLab_env_experience_guide/png6.png">

Once the environment is ready, select **Connect** (连接) and choose a connection method:

| Method | Use case | Requirements |
|--|--|--|
| WebIDE | Lightweight development or access from different devices | Opens directly in the browser. No software installation required. |
| Visual Studio Code | Larger development tasks or a local-editor workflow | Requires an extension to connect to the cloud development environment. |

##### 2.2.2.1 Connect Through WebIDE

The following steps use WebIDE to run a tutorial from cann-learning-hub:
1. Select **Connect**, then **WebIDE**.
2. Wait for the browser-based IDE to load.
3. WebIDE supports up to three separate windows. Use one window where possible.
4. Once connected, the interface resembles VS Code and supports source control and extension installation, as shown below:

<img src="./images/CANNLab_env_experience_guide/png7.png">

> Notes
> - Use Chrome to access WebIDE.
> - If the page freezes or the connection drops, try stopping and restarting the instance.

### 2.3 Run a Tutorial

Once connected, open a tutorial from the repository. This walkthrough uses `cann-learning-hub/tutorials/ascendc_operator_development/02_AscendC_basic/02.02_HelloWorld.ipynb`:

Open **Explorer** in the left sidebar and locate **02.02_HelloWorld.ipynb** in the repository. In the upper-right corner of the notebook, select **Select Kernel** and choose a Python kernel, such as **Python 3.11.4**:

<img src="./images/CANNLab_env_experience_guide/png8.png">

Once selected, **Python 3.11.4** appears in the notebook's upper-right corner. Select the run button to the left of a code cell. When execution succeeds, its output appears below the cell:

<img src="./images/CANNLab_env_experience_guide/png9.png">
