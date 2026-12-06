#include "Types.h"

namespace drum::analysis
{
    namespace
    {
        const char* const names[numCoarseClasses] = { "kick", "snare", "hihat", "tom", "cymbal" };
    }

    const char* className (int cls) noexcept
    {
        return cls >= 0 && cls < numCoarseClasses ? names[cls] : "";
    }

    int classIndex (const std::string& name) noexcept
    {
        for (int i = 0; i < numCoarseClasses; ++i)
            if (name == names[i])
                return i;
        return -1;
    }
}
