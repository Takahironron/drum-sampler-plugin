#include "Types.h"

namespace drum::analysis
{
    namespace
    {
        const char* const names[numCoarseClasses] = { "kick", "snare", "hihat", "tom", "cymbal" };

        // 細かい種類 → 粗い種類（Python の `labels.FINE_TO_COARSE`。粗い名前そのものは `names` で引く）
        struct FineName
        {
            const char* name;
            int cls;
        };
        const FineName fineNames[] = {
            { "snare_rim", snare }, { "snare_sidestick", snare },
            { "hihat_closed", hihat }, { "hihat_open", hihat }, { "hihat_pedal", hihat },
            { "tom_high", tom }, { "tom_mid", tom }, { "tom_low", tom }, { "tom_floor", tom },
            { "ride", cymbal }, { "ride_bell", cymbal }, { "crash", cymbal }, { "china", cymbal }, { "splash", cymbal },
        };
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

    int coarseClassIndex (const std::string& name) noexcept
    {
        const int cls = classIndex (name);
        if (cls >= 0)
            return cls;
        for (const auto& fine : fineNames)
            if (name == fine.name)
                return fine.cls;
        return -1;
    }
}
