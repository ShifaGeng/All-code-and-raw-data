# 选择前10个变量 -------------------------------------------------------------------
rm(list = ls())
library(readxl)
load('NSTE-ACS.rda')
P_dd <- read_xlsx('单因素.xlsx')
# 取前10显著变量
top10 <- P_dd[order(P_dd$P), ][1:10,]

df <- data.frame(Variable = top10$Charcatics,
                 Pvalue = top10$P,
                 logP = -log10(top10$P))

# ggplot 作图
library(ggplot2)
ggplot(df, aes(x = reorder(Variable, logP), y = logP)) +
  geom_bar(stat = "identity", fill = "steelblue") +
   geom_text(aes(label = sprintf("P=%.3f", Pvalue)), hjust = 1, size = 3.5) +
  # geom_hline(yintercept = -log10(0.2), linetype = "dashed", color = "red") +
  coord_flip() +
  labs(title = "-log10(P) of Top 10 Variables",
       x = "Variable",
       y = "-log10(P value)") +
  theme_minimal()
library(export)
graph2pdf(file = 'Figure/Top10_P.pdf',width = 5,height = 5)


