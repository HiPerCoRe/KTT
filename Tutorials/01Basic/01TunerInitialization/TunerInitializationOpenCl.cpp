// KTT tutorial demonstrating how the tuner is initialized.
// Serves more as a sanity check that KTT is working correctly.
// Users are recommended to start with KTT Introductory guide
// at https://github.com/HiPerCoRe/KTT/blob/master/OnboardingGuide.md
// before reading the tutorial's code.

#include <iostream>

#include <Ktt.h>

int main(int argc, char **argv)
{
    // Optional command-line arguments: platform index and device index of the accelerator that the tuner
    // will use. Without them, the first platform and its first device are used. Valid indices for a
    // specific system can be found in the listing printed below.
    ktt::PlatformIndex platformIndex = 0;
    ktt::DeviceIndex deviceIndex = 0;

    if (argc >= 2)
    {
        platformIndex = std::stoul(std::string(argv[1]));

        if (argc >= 3)
        {
            deviceIndex = std::stoul(std::string(argv[2]));
        }
    }

    // Create new tuner which uses OpenCL as compute API.
    ktt::Tuner tuner(platformIndex, deviceIndex, ktt::ComputeApi::OpenCL);

    // The tuner enumerates all available platforms and devices through a single interface, regardless of
    // the compute API. This is a convenience that raw compute APIs do not offer, since each one needs its own
    // enumeration code. The indices printed here are the ones this program accepts as its command-line
    // arguments.
    for (const ktt::PlatformInfo& platform : tuner.GetPlatformInfo())
    {
        std::cout << "Platform " << platform.GetIndex() << ": " << platform.GetString() << "\n";

        for (const ktt::DeviceInfo& device : tuner.GetDeviceInfo(platform.GetIndex()))
        {
            std::cout << "  Device " << device.GetIndex() << ": " << device.GetString() << "\n";
        }
    }

    auto deviceInfo = tuner.GetCurrentDeviceInfo();

    // The full device info was already printed in the listing above, so only its first two lines
    // (device index and name) are shown here.
    const std::string infoString = deviceInfo.GetString();
    const size_t secondLineEnd = infoString.find('\n', infoString.find('\n') + 1);
    std::cout << "Current device info: " << infoString.substr(0, secondLineEnd) << "\n(...)\n";

    std::cout << "Tuner successfully initialized.\n";

    return 0;
}
